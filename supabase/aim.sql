-- The AIM shorting app (docs/aim). Separate from the crypto tables. Paper trading only.
-- aim/run.py writes the tables. The public page can only call the two app_aim_* functions.
-- Needs app_pin from app_close.sql: the page's buttons use the same PIN as closing a coin.
create table if not exists public.aim_state (key text primary key, value jsonb not null);
create table if not exists public.aim_trades (run int not null, ticker text not null, entry_ts timestamptz not null, exit_ts timestamptz not null,
  net_pct float8, pnl_gbp float8, reason text, detail jsonb, primary key (run, ticker, entry_ts));
create table if not exists public.aim_equity (run int not null, ts timestamptz not null, equity float8, open_count int, primary key (run, ts));
create table if not exists public.aim_requests (n bigint generated always as identity primary key, at timestamptz not null default now(),
  action text not null, arg text, done_at timestamptz);
alter table public.aim_state enable row level security;
alter table public.aim_trades enable row level security;
alter table public.aim_equity enable row level security;
alter table public.aim_requests enable row level security;
revoke all on public.aim_state, public.aim_trades, public.aim_equity, public.aim_requests from public, anon, authenticated;

create or replace function public.app_aim_summary()
 returns jsonb
 language sql
 stable
 security definer
 set search_path to 'public'
as $function$
  with st as (select (select value from aim_state where key = 'settings') as s, (select value from aim_state where key = 'account') as a),
  r as (select coalesce((s->>'run')::int, 0) as run from st),
  e as (select ts, equity, row_number() over (order by ts) as i, count(*) over () as c from aim_equity, r where aim_equity.run = r.run),
  t as (select x.* from aim_trades x, r where x.run = r.run)
  select jsonb_build_object(
    'now', now(), 'run', r.run, 'status', coalesce(s->>'status', 'not started'), 'started_at', s->>'started_at', 'reserve', (s->>'reserve')::float8,
    'rules', s->'rules', 'stopped_why', s->>'stopped_why', 'checked_at', s->>'checked_at', 'latest_data', s->>'latest_data', 'watched', (s->>'watched')::int,
    'equity', (select equity from e order by ts desc limit 1),
    'day_start', (select equity from e where ts < date_trunc('day', now() at time zone 'Europe/London') at time zone 'Europe/London' order by ts desc limit 1),
    'open', coalesce(a->'open', '[]'::jsonb),
    'asked', coalesce((select jsonb_agg(jsonb_build_object('action', action, 'arg', arg)) from aim_requests where done_at is null), '[]'::jsonb),
    'totals', (select jsonb_build_object('trades', count(*), 'wins', count(*) filter (where pnl_gbp > 0), 'avg', avg(net_pct), 'pnl', coalesce(sum(pnl_gbp), 0)) from t),
    'trades', coalesce((select jsonb_agg(to_jsonb(q) - 'run' order by q.exit_ts desc) from (select * from t order by exit_ts desc limit 100) q), '[]'::jsonb),
    'curve', coalesce((select jsonb_agg(jsonb_build_array((extract(epoch from ts) / 60)::bigint, round(equity::numeric, 3)) order by ts) from e where i % greatest(1, c / 200) = 0 or i = c), '[]'::jsonb),
    'past', coalesce((select jsonb_agg(p order by p.run desc) from (
        select q.run, min(q.ts) as started, max(q.ts) as ended, (array_agg(q.equity order by q.ts desc))[1] as equity,
          (select count(*) from aim_trades x where x.run = q.run) as trades, (select avg(net_pct) from aim_trades x where x.run = q.run) as avg
        from aim_equity q where q.run < r.run group by q.run) p), '[]'::jsonb))
  from st, r
$function$;
revoke all on function public.app_aim_summary() from public;
grant execute on function public.app_aim_summary() to anon, authenticated;

-- pause, resume, restart (fresh reserve, arg = pounds) or close (arg = ticker). Logged here, done by aim/run.py at its next run.
create or replace function public.app_aim_control(p_action text, p_arg text, p_pin text)
 returns text
 language plpgsql
 security definer
 set search_path to 'public', 'extensions'
as $function$
declare k app_pin;
begin
  select * into k from app_pin where id = 1 for update;
  if k.hash is null then return 'no_pin'; end if;
  if k.since is null or k.since < now() - interval '1 hour' then k.fails := 0; k.since := null; end if;
  if k.fails >= 10 then return 'locked'; end if;
  if p_pin is null or length(p_pin) > 12 or crypt(p_pin, k.hash) <> k.hash then
    update app_pin set fails = k.fails + 1, since = coalesce(k.since, now()) where id = 1;
    return 'wrong_pin';
  end if;
  update app_pin set fails = 0, since = null where id = 1;
  if p_action is null or p_action not in ('pause', 'resume', 'restart', 'close') then return 'bad'; end if;
  if p_action = 'restart' and (coalesce(p_arg, '') !~ '^[0-9]{1,6}$' or p_arg::int < 10) then return 'bad'; end if;
  if p_action = 'close' and not exists (select 1 from aim_state, jsonb_array_elements(value->'open') o where key = 'account' and o->>'ticker' = p_arg) then return 'not_open'; end if;
  if not exists (select 1 from aim_requests where done_at is null and action = p_action and arg is not distinct from p_arg) then
    insert into aim_requests (action, arg) values (p_action, p_arg);
  end if;
  return 'ok';
end $function$;
revoke all on function public.app_aim_control(text, text, text) from public;
grant execute on function public.app_aim_control(text, text, text) to anon, authenticated;
