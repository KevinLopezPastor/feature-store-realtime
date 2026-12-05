// k6 load test for /predict: 50 requests per second, fixed rate, 60 s.
// Run with `make loadtest` while `make serve` (or the compose api) is up.
// The API only accepts pickups in [T, T + 15 min), T = SNAPSHOT_TS = 2024-03-15T18:00Z = 14:00 NYC.

import http from "k6/http";
import { check } from "k6";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";

export const options = {
  scenarios: {
    predict: {
      // Arrival rate, not VUs: requests keep coming at 50/s even if the API slows down,
      // so a slow API shows up as latency instead of a lower request rate.
      executor: "constant-arrival-rate",
      rate: 50,
      timeUnit: "1s",
      duration: "60s",
      preAllocatedVUs: 20,
      maxVUs: 100,
    },
  },
  thresholds: {
    http_req_duration: ["p(95)<50"], // Done-when: p95 under 50 ms
    http_req_failed: ["rate<0.01"],
    checks: ["rate>0.99"],
  },
  summaryTrendStats: ["avg", "p(50)", "p(95)", "p(99)", "max"],
};

const VENDORS = [1, 2];
const RATECODES = [1, 1, 1, 2]; // mostly standard rate, like the data

function pick(list) {
  return list[Math.floor(Math.random() * list.length)];
}

function randInt(lo, hi) {
  return lo + Math.floor(Math.random() * (hi - lo + 1));
}

function pad(n) {
  return String(n).padStart(2, "0");
}

export default function () {
  const body = JSON.stringify({
    pickup_zone_id: randInt(1, 265),
    dropoff_zone_id: randInt(1, 265),
    // NYC wall-clock, inside the replay window [14:00:00, 14:14:59].
    pickup_datetime: `2024-03-15T14:${pad(randInt(0, 14))}:${pad(randInt(0, 59))}`,
    vendor_id: pick(VENDORS),
    ratecode_id: pick(RATECODES),
    passenger_count: randInt(1, 4),
  });

  const res = http.post(`${BASE_URL}/predict`, body, {
    headers: { "Content-Type": "application/json" },
  });

  check(res, {
    "status 200": (r) => r.status === 200,
    "has duration": (r) => r.status === 200 && r.json("duration_min") > 0,
  });
}
