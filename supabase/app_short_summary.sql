-- The Home Screen page's Shorting tab. Same as app_summary, but reads the shorting copy's short_* tables.
-- Needs app_open_values from app_open_values.sql.
create or replace function public.app_short_summary()
 returns jsonb
 language plpgsql
 security definer
 set search_path to 'public'
as $function$
declare s jsonb; a jsonb; v_run int; eq record; eq_old double precision; latest timestamptz;
begin
  begin select value::jsonb into s from short_settings where key = 'settings'; exception when others then s := null; end;
  begin select value::jsonb into a from short_settings where key = 'account'; exception when others then a := null; end;
  v_run := coalesce((s->>'run_id')::int, 0);
  select max(ts) into latest from crypto_5m where product = 'BTC-GBP';
  select e.equity, e.open_positions, e.ts into eq from short_equity e where e.run = v_run order by e.ts::timestamptz desc limit 1;
  select e.equity into eq_old from short_equity e where e.run = v_run and e.ts::timestamptz <= now() - interval '24 hours' order by e.ts::timestamptz desc limit 1;
  return jsonb_build_object(
    'now', now(),
    'checks_relaxed', jsonb_typeof(s->'strict_checks') = 'object',
    'choice', (select jsonb_build_object('id', c->>'id', 'deadline', c->>'deadline', 'options', jsonb_array_length(c->'options'),
        'picked', exists (select 1 from short_events v where v.kind = 'choice' and v.payload::jsonb->>'id' = c->>'id' and v.n > coalesce((c->>'done_n')::int, 0)),
        'best', case when jsonb_typeof(b) = 'object' then jsonb_build_object('rule', b->>'rule', 'failed', b->'failed',
            'train_trades', b->'row'->'train_trades', 'train_net', b->'row'->'train_net_%', 'test_trades', b->'row'->'test_trades', 'test_net', b->'row'->'test_net_%') end)
      from (select s->'choice' as c, coalesce(s->'choice'->'options'->0, s->'choice'->'near') as b) q where jsonb_typeof(c) = 'object'),
    'search', jsonb_build_object('at', s->>'last_retune_at',
        'decision', case when s->>'last_retune_at' is not null then s->'last_suggestion'->>'decision' end,
        'every_hours', (s->>'retune_every_hours')::numeric,
        'locked', coalesce((s->>'lock_params')::boolean, false)),
    'rules', (select jsonb_build_object(
        'params', case when jsonb_typeof(v.payload::jsonb->'params') = 'object' then v.payload::jsonb->'params' end,
        'source', v.payload::jsonb->>'source', 'since', v.ts,
        'coins', case when jsonb_typeof(v.payload::jsonb->'universe') = 'array' then jsonb_array_length(v.payload::jsonb->'universe') end,
        'slots', coalesce((a->>'slots')::int, nullif((s->>'slots')::int, 0)))
      from short_events v where v.kind = 'set_params' order by v.n desc limit 1),
    'latest_data', latest,
    'status', coalesce(s->>'status', 'stopped'),
    'reserve', (s->>'reserve')::numeric,
    'started_at', s->>'started_at',
    'abort_reason', nullif(s->>'abort_reason', ''),
    'buy_stop_reason', nullif(s->>'buy_stop_reason', ''),
    'equity', eq.equity,
    'open_count', eq.open_positions,
    'equity_24h_ago', eq_old,
    'closed_24h', (select jsonb_build_object('trades', count(*), 'wins', count(*) filter (where t.pnl_gbp > 0), 'pnl', coalesce(sum(t.pnl_gbp), 0))
                   from short_trades t where t.run = v_run and t.exit_ts::timestamptz > now() - interval '24 hours'),
    'open', app_open_values(a),
    'closing', coalesce((select jsonb_agg(v.payload::jsonb) from (select payload from short_events where kind = 'close' order by n desc limit 50) v), '[]'::jsonb),
    'trades', coalesce((select jsonb_agg(x) from (select t.coin, t.exit_ts, t.net_pct, t.pnl_gbp, t.reason from short_trades t where t.run = v_run order by t.exit_ts::timestamptz desc limit 1000) x), '[]'::jsonb),
    'totals', (select jsonb_build_object('trades', count(*), 'pnl', coalesce(sum(t.pnl_gbp), 0)) from short_trades t where t.run = v_run),
    'events', coalesce((select jsonb_agg(x) from (select v.ts, v.kind, v.payload::jsonb->>'reason' as reason from short_events v where v.kind in ('abort','buy_stop','start','stop','pause','resume','resume_buying','data_gap') order by v.n desc limit 8) x), '[]'::jsonb),
    'curve_min', coalesce((select jsonb_agg((extract(epoch from c.t) / 60)::bigint order by c.t) from (select e.equity, e.ts::timestamptz t from short_equity e where e.run = v_run and e.ts::timestamptz > now() - interval '48 hours') c), '[]'::jsonb),
    'curve', coalesce((select jsonb_agg(c.equity order by c.t) from (select e.equity, e.ts::timestamptz t from short_equity e where e.run = v_run and e.ts::timestamptz > now() - interval '48 hours') c), '[]'::jsonb)
  );
end $function$;
revoke all on function public.app_short_summary() from public;
grant execute on function public.app_short_summary() to anon, authenticated;
