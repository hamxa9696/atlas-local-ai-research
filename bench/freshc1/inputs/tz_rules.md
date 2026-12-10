# Time zone notes (for scheduling calls)

I book calls in UTC and then tell each client their own local time. I don't want any time zone
library on the laptop (no pip), so here are the rules to code by hand.

## Function

    local_time(utc_text, city) -> str

`utc_text` looks like "2026-03-29T00:59:00Z". Also fine: no trailing Z, a space instead of the T,
no seconds ("2026-03-29 00:59"), spaces around the whole text. Month, day, hour and minute always have
two digits. It always means UTC. Anything else is a ValueError (including impossible dates such as
30 February or hour 24). If `utc_text` or `city` is not a str: TypeError.

The result is the city's local time at that moment as "YYYY-MM-DD HH:MM" (24 hour clock, zero padded,
seconds just dropped, not rounded).

## Cities

City names are not case sensitive and extra spaces are ignored. A city that is not on this list is a ValueError.

| city     | standard offset | summer time |
|----------|-----------------|-------------|
| Tokyo    | UTC+9           | none        |
| Dubai    | UTC+4           | none        |
| Kolkata  | UTC+5:30        | none        |
| London   | UTC+0           | EU rule     |
| Berlin   | UTC+1           | EU rule     |
| Paris    | UTC+1           | EU rule     |
| New York | UTC-5           | US rule     |
| Chicago  | UTC-6           | US rule     |

Short names: "NYC" and "NY" mean New York. "Calcutta" means Kolkata.

## Summer time

Summer time = standard offset plus 1 hour.

- EU rule: starts on the last Sunday of March at 01:00 UTC and ends on the last Sunday of October at
  01:00 UTC. At exactly 01:00 UTC on those two days the new rule already applies.
- US rule: starts on the second Sunday of March and ends on the first Sunday of November.
  New York: starts at 07:00 UTC, ends at 06:00 UTC. Chicago: starts at 08:00 UTC, ends at 07:00 UTC.
  Again, at exactly that moment the new rule already applies.
