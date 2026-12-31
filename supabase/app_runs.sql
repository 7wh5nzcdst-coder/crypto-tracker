-- The Home Screen page's archive: runs that ended when the recommender was restarted. Read-only.
-- app_runs(short): one line per past run that has results, newest first.
-- app_run(short, run): one past run in full, with its account value over time, its rules and its trades.
-- A restart never deletes anything: trades and account values are kept per run in *_trades and *_equity,
-- and each run's events lie between its "start" event and the next one.
create or replace function public.app_runs(p_short boolean)
 returns jsonb
 language plpgsql
 stable
 security definer
 set search_path to 'public'
as $function$
declare p text := case when p_short then 'short' else 'auto' end; r jsonb;
begin
  execute format($q$
    with now_run as (select coalesce((value::jsonb->>'run_id')::int, 0) as run from %1$I where key = 'settings'),
    s as (select (payload::jsonb->>'run_id')::int as run, ts, (payload::jsonb->>'reserve')::float8 as reserve from %2$I where kind = 'start'),
    e as (select run, max(ts::timestamptz) as last_ts, (array_agg(equity order by ts::timestamptz desc))[1] as equity,
            (array_agg(open_positions order by ts::timestamptz desc))[1] as left_open, max(open_positions) as most_open,
            min(equity) as low, max(equity) as high from %3$I group by run),
    t as (select run, count(*) as trades, count(*) filter (where pnl_gbp > 0) as wins, avg(net_pct) as avg_net, sum(pnl_gbp) as pnl from %4$I group by run)
    select coalesce(jsonb_agg(jsonb_build_object('run', s.run, 'started', s.ts, 'ended', e.last_ts, 'reserve', s.reserve, 'equity', e.equity,
        'low', e.low, 'high', e.high, 'left_open', e.left_open, 'most_open', e.most_open, 'trades', coalesce(t.trades, 0), 'wins', coalesce(t.wins, 0),
        'avg_net', t.avg_net, 'pnl', coalesce(t.pnl, 0)) order by s.run desc), '[]'::jsonb)
    from s join e using (run) left join t using (run) where s.run < (select run from now_run)
  $q$, p || '_settings', p || '_events', p || '_equity', p || '_trades') into r;
  return r;
exception when undefined_table then return '[]'::jsonb;      -- that recommender has never run
end $function$;

create or replace function public.app_run(p_short boolean, p_run integer)
 returns jsonb
 language plpgsql
 stable
 security definer
 set search_path to 'public'
as $function$
declare p text := case when p_short then 'short' else 'auto' end; r jsonb;
begin
  execute format($q$
    with first as (select min(n) as n from %1$I where kind = 'start' and (payload::jsonb->>'run_id')::int = $1),
    ev as (select v.n, v.ts, v.kind, v.payload::jsonb as p from %1$I v, first f where v.kind = 'set_params' and v.n >= f.n
            and v.n < coalesce((select min(x.n) from %1$I x where x.kind = 'start' and x.n > f.n), 2147483647)),
    ru as (select n, ts, p->'params' as params, p->>'source' as source, lag(p->'params') over (order by n) as before from ev where jsonb_typeof(p->'params') = 'object'),
    q as (select equity, ts::timestamptz as t, row_number() over (order by ts::timestamptz) as i, count(*) over () as c from %2$I where run = $1)
    select jsonb_build_object(
      'curve_min', coalesce((select jsonb_agg((extract(epoch from t) / 60)::bigint order by t) from q where i %% greatest(1, c / 200) = 0 or i = 1 or i = c), '[]'::jsonb),
      'curve', coalesce((select jsonb_agg(equity order by t) from q where i %% greatest(1, c / 200) = 0 or i = 1 or i = c), '[]'::jsonb),
      'rules', coalesce((select jsonb_agg(jsonb_build_object('since', ts, 'source', source, 'params', params) order by n) from ru where params is distinct from before), '[]'::jsonb),
      'trades', coalesce((select jsonb_agg(x) from (select coin, exit_ts, net_pct, pnl_gbp, reason from %3$I where run = $1 order by exit_ts::timestamptz desc limit 1000) x), '[]'::jsonb))
  $q$, p || '_events', p || '_equity', p || '_trades') into r using p_run;
  return r;
exception when undefined_table then return null;
end $function$;

revoke all on function public.app_runs(boolean), public.app_run(boolean, integer) from public;
grant execute on function public.app_runs(boolean), public.app_run(boolean, integer) to anon, authenticated;
