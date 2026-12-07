-- Refresh the playoff bracket each morning in December and January, so a
-- completed playoff game reaches the site the next day. The weekly update also
-- refreshes it on Mondays, but the last January Monday precedes the national
-- championship. 13:00 UTC follows the latest West Coast finish; the refresh
-- skips outside its reviewed season window and spends three CFBD calls a run.
select cron.schedule('cfb-playoff-refresh-dispatch', '0 13 * 1,12 *', $dispatch$
  select net.http_post(
    url := 'https://api.github.com/repos/renenunezg/momentumcfb/dispatches',
    headers := jsonb_build_object(
      'Authorization', 'Bearer ' || (select decrypted_secret
        from vault.decrypted_secrets where name = 'github_dispatch_pat'),
      'Accept', 'application/vnd.github+json',
      'User-Agent', 'supabase-pg-cron',
      'X-GitHub-Api-Version', '2022-11-28'
    ),
    body := jsonb_build_object('event_type', 'playoff-refresh'),
    timeout_milliseconds := 15000
  )
$dispatch$);
