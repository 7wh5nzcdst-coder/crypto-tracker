// Sends the Home Screen page's push alerts. Run every 5 minutes by pg_cron, so it keeps
// working if the GitHub collector stops. Alerts: abort rules, no rules
// passing the safety checks or every place full (choices to make), collector stale, daily P&L.
// The abort and daily alerts are sent for the buying and the shorting recommender separately.
import webpush from "npm:web-push@3.6.7";
import { createClient } from "npm:@supabase/supabase-js@2.45.4";

const db = createClient(Deno.env.get("SUPABASE_URL")!, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!);
const PAGE = "https://7wh5nzcdst-coder.github.io/crypto-tracker/";
const STALE_MIN = 60;      // GitHub often runs scheduled jobs late
const SUMMARY_HOUR = 20;   // UK time
const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Headers": "authorization, apikey, content-type, x-cron-secret",
  "Access-Control-Allow-Methods": "POST, OPTIONS",
};
const reply = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { ...CORS, "Content-Type": "application/json" } });

async function config(key: string): Promise<string | null> {
  const { data, error } = await db.from("push_config").select("value").eq("key", key).maybeSingle();
  if (error) throw error;
  return data?.value ?? null;
}

async function setup() {
  let pub = await config("vapid_public");
  if (!pub) {
    const k = webpush.generateVAPIDKeys();
    const { error } = await db.from("push_config").upsert(
      [{ key: "vapid_public", value: k.publicKey }, { key: "vapid_private", value: k.privateKey }],
      { onConflict: "key", ignoreDuplicates: true });
    if (error) throw error;
    pub = await config("vapid_public");
  }
  webpush.setVapidDetails(PAGE, pub!, (await config("vapid_private"))!);
}

type Sub = { endpoint: string; p256dh: string; auth: string; created_at: string };

async function send(sub: Sub, title: string, body: string): Promise<number> {
  try {
    const r = await webpush.sendNotification(
      { endpoint: sub.endpoint, keys: { p256dh: sub.p256dh, auth: sub.auth } },
      JSON.stringify({ title, body }), { TTL: 6 * 3600 });
    return r.statusCode;
  } catch (e) {
    const code = (e as { statusCode?: number }).statusCode ?? 0;
    console.error("push failed", code, String((e as { body?: string }).body ?? e).slice(0, 200));
    if (code === 404 || code === 410) await db.from("push_subs").delete().eq("endpoint", sub.endpoint);
    return code;
  }
}

// Sends once per id; the id is only recorded if a device accepted it, so failures retry.
async function once(id: string, subs: Sub[], title: string, body: string): Promise<boolean> {
  const { data } = await db.from("push_sent").select("id").eq("id", id).maybeSingle();
  if (data || subs.length === 0) return false;
  const codes = await Promise.all(subs.map((s) => send(s, title, body)));
  if (!codes.some((c) => c >= 200 && c < 300)) return false;
  await db.from("push_sent").insert({ id });
  return true;
}

const gbp = (n: number) => `${n < 0 ? "-" : "+"}£${Math.abs(n).toFixed(2)}`;

type Book = { events: string; id: string; abort: string; stop: string; daily: string; empty: string | null };
const BUYING: Book = {
  events: "auto_events", id: "", abort: "Abort: everything sold", stop: "Abort rule: buying stopped",
  daily: "Daily paper trading summary", empty: "The automatic recommender has no results yet. Start it on the dashboard.",
};
// Its ids start with "short-", so the two recommenders never hide each other's alerts.
const SHORTING: Book = {
  events: "short_events", id: "short-", abort: "Shorting abort: everything bought back", stop: "Abort rule: shorting stopped",
  daily: "Daily shorting summary", empty: null,      // no daily alert until it has results
};

// deno-lint-ignore no-explicit-any
async function recommenderAlerts(subs: Sub[], book: Book, s: any): Promise<string[]> {
  const sent: string[] = [];
  // Abort rules (both of them)
  const since = new Date(Date.now() - 24 * 3600e3);
  const { data: events, error: ee } = await db.from(book.events).select("n, ts, kind, payload")
    .in("kind", ["abort", "buy_stop"]).order("n", { ascending: false }).limit(10);
  if (ee) throw ee;
  for (const ev of events ?? []) {
    const at = new Date(ev.ts);
    if (at < since) continue;
    let reason = "";
    try { reason = JSON.parse(ev.payload).reason ?? ""; } catch { /* keep blank */ }
    const title = ev.kind === "abort" ? book.abort : book.stop;
    const fresh = subs.filter((x) => new Date(x.created_at) <= at);
    if (await once(`${book.id}evt:${ev.n}:${ev.ts}`, fresh, title, reason || "Paper account abort rule triggered.")) sent.push(title);
  }

  // No rules passed the safety checks: the recommender wrote the question itself. Only while it still matters.
  const { data: asks, error: ae } = await db.from(book.events).select("n, ts, payload")
    .eq("kind", "ask").order("n", { ascending: false }).limit(1);
  if (ae) throw ae;
  for (const ev of asks ?? []) {
    const q = JSON.parse(ev.payload);
    const until = q.deadline ? new Date(q.deadline) : new Date(new Date(ev.ts).getTime() + 3 * 3600e3);
    if (until < new Date() || s.choice?.id !== q.id || s.choice?.picked) continue;
    if (await once(`${book.id}ask:${ev.n}:${ev.ts}`, subs, q.title, q.body)) sent.push(q.title);
  }

  // Every place is full and another coin qualified: raise the peak? Only while the question is open.
  const { data: peaks, error: pe } = await db.from(book.events).select("n, ts, payload")
    .eq("kind", "peak_ask").order("n", { ascending: false }).limit(1);
  if (pe) throw pe;
  for (const ev of peaks ?? []) {
    const q = JSON.parse(ev.payload);
    if (s.peak?.ask?.id !== q.id || s.peak.ask.picked || s.status !== "running") continue;
    if (await once(`${book.id}peak:${ev.n}:${ev.ts}`, subs, q.title, q.body)) sent.push(q.title);
  }

  // Daily profit and loss summary
  const uk = Object.fromEntries(new Intl.DateTimeFormat("en-GB", {
    timeZone: "Europe/London", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", hourCycle: "h23",
  }).formatToParts(new Date()).map((p) => [p.type, p.value]));
  if (Number(uk.hour) >= SUMMARY_HOUR) {
    let body: string | null;
    if (s.equity == null) {
      body = book.empty;
    } else {
      const day = s.equity - (s.equity_24h_ago ?? s.reserve);
      const c = s.closed_24h;
      body = `Last 24h: ${gbp(day)}. Since start: ${gbp(s.equity - s.reserve)}. ` +
        `${c.trades} trades closed, ${c.wins} won. ${s.open_count ?? 0} open. Status: ${s.status.replace("_", " ")}.`;
    }
    if (body && await once(`${book.id}daily:${uk.year}-${uk.month}-${uk.day}`, subs, book.daily, body)) sent.push(book.daily);
  }
  return sent;
}

async function run() {
  const { data: subs, error } = await db.from("push_subs").select("*");
  if (error) throw error;
  if (!subs?.length) return { subscribers: 0 };
  const sent: string[] = [];
  const { data: s, error: se } = await db.rpc("app_summary");
  if (se) throw se;

  sent.push(...await recommenderAlerts(subs, BUYING, s));

  // Collector failing or stopped (judged by the newest stored candle)
  if (s.latest_data) {
    const age = (Date.now() - new Date(s.latest_data).getTime()) / 60000;
    const since = await config("stale_since");
    if (age > STALE_MIN) {
      const mark = since ?? s.latest_data;
      if (!since) await db.from("push_config").upsert({ key: "stale_since", value: mark });
      if (await once(`stale:${mark}`, subs, "Collector has stopped",
        `No new prices for ${Math.round(age)} minutes. Check the Actions tab on GitHub.`)) sent.push("stale");
    } else if (since) {
      if (await once(`recovered:${since}`, subs, "Collector is running again", "New prices are arriving.")) sent.push("recovered");
      await db.from("push_config").delete().eq("key", "stale_since");
    }
  }

  // The separate Kraken and Binance jobs
  for (const name of ["Kraken", "Binance"]) {
    const { data: row } = await db.from(`${name.toLowerCase()}_state`).select("value").eq("key", "state").maybeSingle();
    if (!row) continue;
    const until = JSON.parse(row.value).until;
    const late = (Date.now() - new Date(until).getTime()) / 60000;
    if (late > STALE_MIN && await once(`${name}:${until}`, subs, `${name} collector has stopped`,
      `No new ${name} prices for ${Math.round(late)} minutes. Check the Actions tab on GitHub.`)) sent.push(name);
  }

  // The shorting recommender. A fault here must not hold up the alerts above.
  try {
    const { data: short, error: he } = await db.rpc("app_short_summary");
    if (he) throw he;
    sent.push(...await recommenderAlerts(subs, SHORTING, short));
  } catch (e) {
    console.error("shorting alerts failed", e);
  }
  return { subscribers: subs.length, sent };
}

Deno.serve(async (req) => {
  if (req.method === "OPTIONS") return new Response("ok", { headers: CORS });
  try {
    await setup();
    const input = await req.json().catch(() => ({}));
    if (input.action === "test") {
      const { data: sub } = await db.from("push_subs").select("*").eq("endpoint", String(input.endpoint)).maybeSingle();
      if (!sub) return reply({ error: "not registered" }, 404);
      const id = `test:${new Date().toISOString().slice(0, 16)}:${sub.endpoint.slice(-24)}`;
      const ok = await once(id, [sub], "Alerts are on", "This is a test from your crypto tracker.");
      return reply({ ok });
    }
    if (req.headers.get("x-cron-secret") !== await config("cron_secret")) return reply({ error: "forbidden" }, 403);
    return reply(await run());
  } catch (e) {
    console.error(e);
    return reply({ error: "failed" }, 500);
  }
});
