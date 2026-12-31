-- Closing one open position by hand from the Home Screen page.
-- The page is public, so a close needs the PIN that is set on the dashboard. Only a hash of it is kept, and ten
-- wrong tries in an hour block the page (not the dashboard) for the rest of that hour.
-- app_close only logs a "close" event. The recommender closes the position at the next price (see step in auto_recommender.py).
create table if not exists public.app_pin (id int primary key default 1 check (id = 1), hash text not null, fails int not null default 0, since timestamptz);
alter table public.app_pin enable row level security;
revoke all on public.app_pin from public, anon, authenticated;

create or replace function public.app_set_pin(p_pin text)
 returns void
 language plpgsql
 set search_path to 'public', 'extensions'
as $function$
begin
  if p_pin is null or p_pin !~ '^[0-9]{6,12}$' then raise exception 'The PIN must be 6 to 12 digits'; end if;
  insert into app_pin (id, hash) values (1, crypt(p_pin, gen_salt('bf', 8)))
    on conflict (id) do update set hash = excluded.hash, fails = 0, since = null;
end $function$;
revoke all on function public.app_set_pin(text) from public, anon, authenticated;

create or replace function public.app_close(p_short boolean, p_coin text, p_at text, p_pin text)
 returns text
 language plpgsql
 security definer
 set search_path to 'public', 'extensions'
as $function$
declare k app_pin; a jsonb; st text; asked boolean; body text;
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
  if p_short then
    select value::jsonb into a from short_settings where key = 'account';
    select value::jsonb->>'status' into st from short_settings where key = 'settings';
  else
    select value::jsonb into a from auto_settings where key = 'account';
    select value::jsonb->>'status' into st from auto_settings where key = 'settings';
  end if;
  if coalesce(st, 'stopped') in ('stopped', 'aborted') or not exists (
      select 1 from jsonb_array_elements(case when jsonb_typeof(a->'open') = 'array' then a->'open' else '[]'::jsonb end) p
      where p->>'coin' = p_coin and p->>'entry_ts' = p_at) then return 'not_open'; end if;
  body := jsonb_build_object('coin', p_coin, 'entry_ts', p_at)::text;
  if p_short then
    if not exists (select 1 from short_events v where v.kind = 'close' and v.payload::jsonb @> body::jsonb) then
      insert into short_events (n, ts, kind, payload) select coalesce(max(n), 0) + 1, to_char(clock_timestamp() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'close', body from short_events;
    end if;
  else
    if not exists (select 1 from auto_events v where v.kind = 'close' and v.payload::jsonb @> body::jsonb) then
      insert into auto_events (n, ts, kind, payload) select coalesce(max(n), 0) + 1, to_char(clock_timestamp() at time zone 'utc', 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'close', body from auto_events;
    end if;
  end if;
  return 'ok';
end $function$;
revoke all on function public.app_close(boolean, text, text, text) from public;
grant execute on function public.app_close(boolean, text, text, text) to anon, authenticated;

-- Both summaries list the closes already asked for, so the page can say so.
do $do$
declare f text; d text; ev text;
begin
  foreach f in array array['app_summary', 'app_short_summary'] loop
    d := pg_get_functiondef(('public.' || f)::regproc);
    if position('''closing''' in d) > 0 then continue; end if;
    if position('''open'', app_open_values(a),' in d) = 0 then raise exception '% has changed, so closing was not added', f; end if;
    ev := case f when 'app_summary' then 'auto_events' else 'short_events' end;
    execute replace(d, '''open'', app_open_values(a),', '''open'', app_open_values(a),
    ''closing'', coalesce((select jsonb_agg(v.payload::jsonb) from (select payload from ' || ev || ' where kind = ''close'' order by n desc limit 50) v), ''[]''::jsonb),');
  end loop;
end $do$;
