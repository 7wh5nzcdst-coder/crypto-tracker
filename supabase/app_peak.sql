-- Adds `peak` to app_summary and app_short_summary: the most coins held at once so far, the most allowed,
-- the stake that gives each new coin, and the open question about raising it.
create or replace function public.app_peak(s jsonb, a jsonb, picked int)
 returns jsonb
 language sql
 immutable
 set search_path to 'public'
as $function$
  select jsonb_build_object('held', (a->>'peak_held')::int, 'limit', n.slots, 'stake', coalesce((a->>'reserve')::float8, (s->>'reserve')::float8) / n.slots,
    'ask', case when jsonb_typeof(s->'peak_ask') = 'object' then jsonb_build_object('id', s->'peak_ask'->>'id', 'at', s->'peak_ask'->>'at',
      'options', s->'peak_ask'->'options', 'picked', coalesce(picked, 0) > coalesce((s->>'peak_done_n')::int, 0)) end)
  from (select coalesce((a->>'slots')::int, nullif((s->>'slots')::int, 0), nullif((s->>'slots_resolved')::int, 0)) as slots) n
$function$;
revoke all on function public.app_peak(jsonb, jsonb, int) from public, anon, authenticated;

do $do$
declare r record; d text; was constant text := $x$'latest_data', latest,$x$;
begin
  for r in select * from (values ('app_summary', 'auto_events'), ('app_short_summary', 'short_events')) v(f, ev) loop
    d := pg_get_functiondef(('public.' || r.f)::regproc);
    if position('app_peak(' in d) > 0 then continue; end if;
    if position(was in d) = 0 then raise exception '% has changed, so the peak was not added', r.f; end if;
    execute replace(d, was, format($x$'peak', app_peak(s, a, (select max(v.n)::int from %s v where v.kind = 'peak_choice')),
    'latest_data', latest,$x$, r.ev));
  end loop;
end $do$;
