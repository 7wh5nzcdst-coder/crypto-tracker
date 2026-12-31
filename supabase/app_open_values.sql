-- Adds to each open position in app_summary and app_short_summary: its starting value in pounds, the coin's
-- latest stored price, and what the position would be worth if closed at that price. The value uses the same
-- sums as position_value in paper_trading.py (after spread, fees and, for shorts, borrowing).
create or replace function public.app_open_values(a jsonb)
 returns jsonb
 language sql
 stable
 set search_path to 'public'
as $function$
  select coalesce(jsonb_agg(p || jsonb_build_object('stake', x.stake, 'price', c.close, 'price_at', c.ts,
      'value', x.stake * case when x.side = 'short'
        then 1 + (1 - x.sp / 2) * (1 - x.fee) - c.close * (1 + x.sp / 2) * (1 + x.fee) / x.entry
             - x.borrow / 100 * (1 + floor(greatest(extract(epoch from c.ts - x.since), 0) / 14400))
        else c.close * (1 - x.sp / 2) * (1 - x.fee) / (x.entry * (1 + x.sp / 2) * (1 + x.fee)) end) order by o.n), '[]'::jsonb)
  from jsonb_array_elements(case when jsonb_typeof(a->'open') = 'array' then a->'open' else '[]'::jsonb end) with ordinality o(p, n)
  cross join lateral (select coalesce((p->>'stake')::float8, (a->>'reserve')::float8 / nullif((a->>'slots')::float8, 0)) as stake, (p->>'entry_px')::float8 as entry,
      (p->>'entry_ts')::timestamptz as since, (p->>'sp')::float8 as sp, coalesce((p->>'fee')::float8, 0) as fee,
      coalesce(p->'params'->>'side', 'long') as side, coalesce((p->'params'->>'borrow_pct')::float8, 0) as borrow) x
  left join lateral (select k.close::float8 as close, k.ts from crypto_5m k where k.product = p->>'coin' and k.close is not null
      order by k.ts desc limit 1) c on true
$function$;
revoke all on function public.app_open_values(jsonb) from public, anon, authenticated;

-- Both summaries keep everything else they return.
do $do$
declare f text; d text; was constant text := $x$case when jsonb_typeof(a->'open') = 'array' then a->'open' else '[]'::jsonb end$x$;
begin
  foreach f in array array['app_summary', 'app_short_summary'] loop
    d := pg_get_functiondef(('public.' || f)::regproc);
    if position('app_open_values(a)' in d) > 0 then continue; end if;
    if position(was in d) = 0 then raise exception '% has changed, so open values were not added', f; end if;
    execute replace(d, was, 'app_open_values(a)');
  end loop;
end $do$;
