# the owner's CRM webhook retries (policy v3, December 2026)

Function: retry_schedule(first_failure, max_attempts=6) -> list of datetimes, in code/retry.py

When a delivery fails the first time, we retry up to max_attempts times. The function returns the time of each retry, in order.

- Delay before retry number k (k = 1, 2, 3, ...) is 30 seconds x 3^(k-1), but never more than 3600 seconds.
  So: 30 s, 90 s, 270 s, 810 s, 2430 s, then 3600 s every time.
- Retry k is counted from retry k-1 (retry 1 from first_failure), using the time AFTER any moves described next.
- Maintenance window: our servers do not accept deliveries from 02:00:00 UTC up to (not including) 04:00:00 UTC.
  If a retry would land in that window, move it to exactly 04:00:00 UTC of the same day. The next delay is still the
  k+1-th delay (the sequence does not restart), counted from the moved time. 04:00:00 itself is fine, it is not moved.
- first_failure must be a datetime WITH a timezone (any offset); a datetime without a timezone is a ValueError, and
  something that is not a datetime at all (for example a date or a string) is a TypeError.
  Work in UTC: every returned time is a timezone-aware datetime in UTC (offset 0).
- max_attempts must be a whole number (an int; True/False and floats are not allowed) from 0 to 10, otherwise ValueError.
  0 gives an empty list.
- The function must not change its arguments.
