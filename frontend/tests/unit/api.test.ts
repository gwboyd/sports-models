import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchApi, fetchSupplementalApi, UpstreamApiError } from "@/app/lib/api";

describe("fetchApi", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it("uses the server endpoint, authorization header, and revalidation value", async () => {
    vi.stubEnv("ENDPOINT", "https://api.example.test/");
    vi.stubEnv("AUTHORIZATION_TOKEN", "test-token");
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify({ ok: true }), { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);

    await expect(fetchApi<{ ok: boolean }>("nfl-picks", 300)).resolves.toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledWith("https://api.example.test/nfl-picks", {
      headers: { Authorization: "test-token" },
      signal: expect.any(AbortSignal),
      next: { revalidate: 300 },
    });
  });

  it("throws a typed error for unsuccessful upstream responses", async () => {
    vi.stubEnv("ENDPOINT", "https://api.example.test");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 503, statusText: "Unavailable" })));

    await expect(fetchApi("nfl-picks")).rejects.toBeInstanceOf(UpstreamApiError);
  });

  it("lets supplemental data fail without taking down its page", async () => {
    vi.stubEnv("ENDPOINT", "https://api.example.test");
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(null, { status: 503, statusText: "Unavailable" })));
    vi.spyOn(console, "error").mockImplementation(() => undefined);

    await expect(fetchSupplementalApi("nfl-pick-results")).resolves.toBeNull();
  });

  it("cancels stalled supplemental requests after their shorter deadline", async () => {
    vi.stubEnv("ENDPOINT", "https://api.example.test");
    const controller = new AbortController();
    const timeout = vi.spyOn(AbortSignal, "timeout").mockReturnValue(controller.signal);
    vi.stubGlobal("fetch", vi.fn((_url, { signal }: RequestInit) => new Promise((_resolve, reject) => {
      signal?.addEventListener("abort", () => reject(signal.reason));
    })));
    vi.spyOn(console, "error").mockImplementation(() => undefined);
    const result = fetchSupplementalApi("nfl-pick-results?latest=true");
    controller.abort(new DOMException("Timed out", "TimeoutError"));
    await expect(result).resolves.toBeNull();
    expect(timeout).toHaveBeenCalledWith(5_000);
  });
});
