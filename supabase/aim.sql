-- The AIM app (docs/aim): a buying and a shorting paper account. Separate from the crypto tables.
-- aim/run.py writes the tables. The public page can only call the app_aim_* functions.
-- Needs app_pin from app_close.sql: the page's buttons use the same PIN as closing a coin.
-- side is 'long' (buying) or 'short'. aim_state holds <side>_settings, <side>_account and watch.
create table if not exists public.aim_state (key text primary key, value jsonb not null);
create table if not exists public.aim_book_trades (side text not null, run int not null, ticker text not null, entry_ts timestamptz not null, exit_ts timestamptz not null,
  net_pct float8, pnl_gbp float8, reason text, detail jsonb, primary key (side, run, ticker, entry_ts));
create table if not exists public.aim_book_values (side text not null, run int not null, ts timestamptz not null, equity float8, open_count int, primary key (side, run, ts));
create table if not exists public.aim_events (n bigint generated always as identity primary key, side text not null, run int not null, ts timestamptz not null, kind text not null, reason text);
create table if not exists public.aim_book_requests (n bigint generated always as identity primary key, at timestamptz not null default now(),
  side text not null, action text not null, arg text, done_at timestamptz);
alter table public.aim_state enable row level security;
alter table public.aim_book_trades enable row level security;
alter table public.aim_book_values enable row level security;
alter table public.aim_events enable row level security;
alter table public.aim_book_requests enable row level security;
revoke all on public.aim_state, public.aim_book_trades, public.aim_book_values, public.aim_events, public.aim_book_requests from public, anon, authenticated;

create or replace function public.app_aim_summary(p_short boolean)
 returns jsonb
 language sql
 stable
 security definer
 set search_path to 'public'
as $function$
  with w as (select case when p_short then 'short' else 'long' end as side),
  st as (select side, (select value from aim_state where key = side || '_settings') as s, (select value from aim_state where key = side || '_account') as a from w),
  r as (select side, coalesce((s->>'run')::int, 0) as run from st),
  e as (select ts, equity, open_count, row_number() over (order by ts) as i, count(*) over () as c from aim_book_values q join r using (side, run)),
  t as (select x.* from aim_book_trades x join r using (side, run))
  select jsonb_build_object(
    'now', now(), 'run', r.run, 'status', coalesce(s->>'status', 'not started'), 'started_at', s->>'started_at', 'reserve', (s->>'reserve')::float8,
    'rules', s->'rules', 'rules_since', s->>'rules_since', 'stopped_why', s->>'stopped_why', 'checked_at', s->>'checked_at', 'latest_data', s->>'latest_data',
    'watched', (s->>'watched')::int, 'most_open', (s->>'most_open')::int,
    'equity', (select equity from e order by ts desc limit 1),
    'day_start', (select equity from e where ts < date_trunc('day', now() at time zone 'Europe/London') at time zone 'Europe/London' order by ts desc limit 1),
    'open', coalesce(a->'open', '[]'::jsonb),
    'asked', coalesce((select jsonb_agg(jsonb_build_object('action', action, 'arg', arg)) from aim_book_requests q where q.side = r.side and done_at is null), '[]'::jsonb),
    'totals', (select jsonb_build_object('trades', count(*), 'wins', count(*) filter (where pnl_gbp > 0), 'avg', avg(net_pct), 'pnl', coalesce(sum(pnl_gbp), 0)) from t),
    'trades', coalesce((select jsonb_agg(detail - 'path' - 'rules' order by exit_ts desc) from (select * from t order by exit_ts desc limit 200) q), '[]'::jsonb),
    'events', coalesce((select jsonb_agg(jsonb_build_object('ts', ts, 'kind', kind, 'reason', reason) order by n desc) from (select * from aim_events v where v.side = r.side order by n desc limit 8) v), '[]'::jsonb),
    'curve', coalesce((select jsonb_agg(jsonb_build_array((extract(epoch from ts) / 60)::bigint, round(equity::numeric, 3)) order by ts) from e where i % greatest(1, c / 200) = 0 or i = c), '[]'::jsonb))
  from st join r using (side)
$function$;

-- The price path and the rules of one closed trade, fetched only when it is tapped.
create or replace function public.app_aim_trade(p_short boolean, p_run integer, p_ticker text, p_entry bigint)
 returns jsonb language sql stable security definer set search_path to 'public'
as $function$
  select detail from aim_book_trades where side = case when p_short then 'short' else 'long' end and run = p_run and ticker = p_ticker and entry_ts = to_timestamp(p_entry)
$function$;

-- Past runs, newest first, and one of them in full.
create or replace function public.app_aim_runs(p_short boolean)
 returns jsonb language sql stable security definer set search_path to 'public'
as $function$
  with w as (select case when p_short then 'short' else 'long' end as side),
  now_run as (select side, coalesce((select (value->>'run')::int from aim_state where key = side || '_settings'), 0) as run from w),
  e as (select q.run, min(q.ts) as started, max(q.ts) as ended, (array_agg(q.equity order by q.ts))[1] as first, (array_agg(q.equity order by q.ts desc))[1] as equity, min(q.equity) as low, max(q.equity) as high,
      max(q.open_count) as most_open, (array_agg(q.open_count order by q.ts desc))[1] as left_open
    from aim_book_values q join now_run n on q.side = n.side and q.run < n.run group by q.run),
  t as (select x.run, count(*) as trades, count(*) filter (where pnl_gbp > 0) as wins, avg(net_pct) as avg, sum(pnl_gbp) as pnl from aim_book_trades x join w using (side) group by x.run)
  select coalesce(jsonb_agg(jsonb_build_object('run', e.run, 'started', started, 'ended', ended,
      'reserve', coalesce((select max(reason::float8) from aim_events v, w where v.side = w.side and v.run = e.run and v.kind = 'start'), first), 'equity', equity, 'low', low, 'high', high, 'most_open', most_open,
      'left_open', left_open, 'trades', coalesce(trades, 0), 'wins', coalesce(wins, 0), 'avg', avg, 'pnl', coalesce(pnl, 0)) order by e.run desc), '[]'::jsonb)
  from e left join t on t.run = e.run
$function$;

create or replace function public.app_aim_run(p_short boolean, p_run integer)
 returns jsonb language sql stable security definer set search_path to 'public'
as $function$
  with w as (select case when p_short then 'short' else 'long' end as side),
  q as (select ts, equity, row_number() over (order by ts) as i, count(*) over () as c from aim_book_values join w using (side) where run = p_run)
  select jsonb_build_object(
    'curve', coalesce((select jsonb_agg(jsonb_build_array((extract(epoch from ts) / 60)::bigint, round(equity::numeric, 3)) order by ts) from q where i % greatest(1, c / 200) = 0 or i = c), '[]'::jsonb),
    'rules', (select detail->'rules' from aim_book_trades join w using (side) where run = p_run order by exit_ts desc limit 1),
    'trades', coalesce((select jsonb_agg(detail - 'path' - 'rules' order by exit_ts desc) from (select * from aim_book_trades join w using (side) where run = p_run order by exit_ts desc limit 200) x), '[]'::jsonb))
$function$;

-- pause, resume, restart (fresh reserve, arg = pounds) or close (arg = ticker). Logged here, done by aim/run.py at its next run.
create or replace function public.app_aim_control(p_short boolean, p_action text, p_arg text, p_pin text)
 returns text
 language plpgsql
 security definer
 set search_path to 'public', 'extensions'
as $function$
declare k app_pin; v_side text := case when p_short then 'short' else 'long' end;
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
  if p_short is null or p_action is null or p_action not in ('pause', 'resume', 'restart', 'close') then return 'bad'; end if;
  if p_action = 'restart' and (coalesce(p_arg, '') !~ '^[0-9]{1,6}$' or p_arg::int < 10) then return 'bad'; end if;
  if p_action = 'close' and not exists (select 1 from aim_state, jsonb_array_elements(value->'open') o where key = v_side || '_account' and o->>'ticker' = p_arg) then return 'not_open'; end if;
  if not exists (select 1 from aim_book_requests where done_at is null and side = v_side and action = p_action and arg is not distinct from p_arg) then
    insert into aim_book_requests (side, action, arg) values (v_side, p_action, p_arg);
  end if;
  return 'ok';
end $function$;

revoke all on function public.app_aim_summary(boolean), public.app_aim_trade(boolean, integer, text, bigint), public.app_aim_runs(boolean), public.app_aim_run(boolean, integer),
  public.app_aim_control(boolean, text, text, text) from public;
grant execute on function public.app_aim_summary(boolean), public.app_aim_trade(boolean, integer, text, bigint), public.app_aim_runs(boolean), public.app_aim_run(boolean, integer),
  public.app_aim_control(boolean, text, text, text) to anon, authenticated;
