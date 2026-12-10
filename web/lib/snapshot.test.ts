import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import snapshot from "./metrics.snapshot.json";

const REPO = join(process.cwd(), "..");
const read = (p: string) => JSON.parse(readFileSync(join(REPO, p), "utf8"));

describe("metrics snapshot for the static site", () => {
  it("is a verbatim copy of the tracked eval files (minus per_question)", () => {
    const { per_question: _omitted, ...evals } = read("evals/results.json");
    expect(snapshot.evals).toEqual(evals);
    expect("per_question" in (snapshot.evals as object)).toBe(false);
    expect(snapshot.answers_v2).toEqual(read("evals/report_7b_v2.txt"));
    expect(snapshot.answers_v2_file).toBe("report_7b_v2.txt");
  });
  it("has the fields the architecture page reads", () => {
    const a = snapshot.answers_v2 as { n_test: number; test: { n: number } };
    expect(a.n_test).toBeGreaterThan(0);
    expect(a.test.n).toBe(a.n_test);
    expect((snapshot.evals as { retrieval?: object }).retrieval).toBeTruthy();
    expect(snapshot.answers).toBeNull();
  });
});
