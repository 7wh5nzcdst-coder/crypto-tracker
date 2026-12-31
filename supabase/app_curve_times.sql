-- Adds curve_min to app_summary and app_short_summary: the time of each point of the account chart, in minutes since 1970,
-- so the Home Screen page can draw a time axis. Does nothing if it is already there.
do $do$
declare f text; d text; line text;
begin
  foreach f in array array['app_summary', 'app_short_summary'] loop
    d := pg_get_functiondef(f::regproc);
    continue when position('curve_min' in d) > 0;
    line := substring(d from $x$'curve', coalesce\(\(select jsonb_agg\(c\.equity order by c\.t\)[^\n]*$x$);
    if line is null then raise exception 'no chart line in %', f; end if;
    execute replace(d, line, replace(replace(line, '''curve''', '''curve_min'''), 'c.equity order', '(extract(epoch from c.t) / 60)::bigint order') || E',\n    ' || line);
  end loop;
end $do$;
