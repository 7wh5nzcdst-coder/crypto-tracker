-- The Home Screen page's price chart for one trade, and for a closed trade its details and the rules it ran under.
-- Those rules are the last ones set before the bar that signalled the trade (one bar before entry); a trade keeps
-- them until it closes, as in advance_account in paper_trading.py.
-- Only answers for a position or trade the recommenders made:
-- p_at is the entry time of an open position, or the exit time of a closed trade.
-- Prices are 5-minute closes while those are kept (48 hours), then one close an hour.
create or replace function public.app_price_path(p_short boolean, p_coin text, p_at text)
 returns jsonb
 language plpgsql
 stable
 security definer
 set search_path to 'public'
as $function$
declare a jsonb; t record; pts jsonb; r jsonb;
begin
  if p_short then
    select value::jsonb into a from short_settings where key = 'account';
    select x.entry_ts, x.exit_ts, x.entry_px, x.exit_px, x.stake, x.streak, x.signal_gain_pct as gain into t from short_trades x where x.coin = p_coin and x.exit_ts = p_at order by x.run desc limit 1;
  else
    select value::jsonb into a from auto_settings where key = 'account';
    select x.entry_ts, x.exit_ts, x.entry_px, x.exit_px, x.stake, x.streak, x.signal_gain_pct as gain into t from auto_trades x where x.coin = p_coin and x.exit_ts = p_at order by x.run desc limit 1;
  end if;
  if t.entry_ts is null then
    select p->>'entry_ts' as entry_ts, null::text as exit_ts, (p->>'entry_px')::float8 as entry_px, null::float8 as exit_px,
        null::float8 as stake, null::int as streak, null::float8 as gain into t
      from jsonb_array_elements(case when jsonb_typeof(a->'open') = 'array' then a->'open' else '[]'::jsonb end) p
      where p->>'coin' = p_coin and p->>'entry_ts' = p_at limit 1;
  end if;
  if t.entry_ts is null then return null; end if;
  select jsonb_agg(jsonb_build_array(extract(epoch from q.ts)::bigint, q.px) order by q.ts) into pts from (
    select k.ts, k.close::float8 as px from crypto_5m k
      where k.product = p_coin and k.close is not null and k.ts > t.entry_ts::timestamptz and k.ts < coalesce(t.exit_ts::timestamptz, 'infinity')
    union all
    select h.hour::timestamptz + interval '55 minutes', h.close from crypto_hourly h
      where h.product = p_coin and h.close is not null and h.hour::timestamptz + interval '55 minutes' > t.entry_ts::timestamptz
        and h.hour::timestamptz + interval '55 minutes' < coalesce(t.exit_ts::timestamptz, 'infinity')
        and not exists (select 1 from crypto_5m k where k.product = p_coin and k.ts >= h.hour::timestamptz and k.ts < h.hour::timestamptz + interval '1 hour')
    union all select t.entry_ts::timestamptz, t.entry_px
    union all select t.exit_ts::timestamptz, t.exit_px where t.exit_ts is not null) q;
  if t.exit_ts is null then return jsonb_build_object('closed', false, 'points', pts); end if;
  if p_short then
    select v.payload::jsonb into r from short_events v where v.kind = 'set_params' and v.ts::timestamptz <= t.entry_ts::timestamptz - interval '5 minutes'
      order by v.ts::timestamptz desc, v.n desc limit 1;
  else
    select v.payload::jsonb into r from auto_events v where v.kind = 'set_params' and v.ts::timestamptz <= t.entry_ts::timestamptz - interval '5 minutes'
      order by v.ts::timestamptz desc, v.n desc limit 1;
  end if;
  return jsonb_build_object('closed', true, 'points', pts, 'entry_ts', t.entry_ts, 'stake', t.stake, 'streak', t.streak, 'gain', t.gain,
    'source', r->>'source', 'rules', case when jsonb_typeof(r->'params') = 'object' then r->'params' end);
end $function$;
revoke all on function public.app_price_path(boolean, text, text) from public;
grant execute on function public.app_price_path(boolean, text, text) to anon, authenticated;
