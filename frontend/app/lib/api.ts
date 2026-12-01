import "server-only";

export const NFL_PICKS_KEY = "nfl-picks";
export const NFL_PICK_RESULTS_KEY = "nfl-pick-results";
export const CFB_PICKS_KEY = "cfb-picks";
export const CFB_PICK_RESULTS_KEY = "cfb-pick-results";
export const NBA_FIRST_BASKET_PICKS_KEY = "nba-first-basket-picks";

export class UpstreamApiError extends Error {
  constructor(
    public readonly path: string,
    public readonly status: number,
    public readonly statusText: string,
  ) {
    super(`Failed to fetch ${path}: ${status}`);
    this.name = "UpstreamApiError";
  }
}

function getEndpoint(): string {
  const endpoint = process.env.ENDPOINT?.replace(/\/+$/, "");
  if (!endpoint) {
    throw new Error("ENDPOINT must be configured for server-side model data requests.");
  }
  return endpoint;
}

export async function fetchApi<T>(path: string, revalidateSeconds = 300, timeoutMs = 20_000): Promise<T> {
  const response = await fetch(`${getEndpoint()}/${path}`, {
    headers: { Authorization: process.env.AUTHORIZATION_TOKEN ?? "" },
    signal: AbortSignal.timeout(timeoutMs),
    ...(process.env.NODE_ENV === "development"
      ? { cache: "no-store" as const }
      : { next: { revalidate: revalidateSeconds } }),
  });

  if (!response.ok) {
    console.error("Model API request failed", { path, status: response.status });
    throw new UpstreamApiError(path, response.status, response.statusText);
  }

  return (await response.json()) as T;
}

export async function fetchOptionalApi<T>(path: string, revalidateSeconds = 300, timeoutMs = 20_000): Promise<T | null> {
  try {
    return await fetchApi<T>(path, revalidateSeconds, timeoutMs);
  } catch (error) {
    if (error instanceof UpstreamApiError && error.status === 404) return null;
    throw error;
  }
}

export async function fetchSupplementalApi<T>(path: string, revalidateSeconds = 300): Promise<T | null> {
  try {
    return await fetchOptionalApi<T>(path, revalidateSeconds, 5_000);
  } catch (error) {
    console.error("Supplemental model data unavailable; rendering without it", { path, error });
    return null;
  }
}
