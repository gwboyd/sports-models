"use client";

import { RouteErrorBoundary } from "@/app/components/RouteErrorBoundary";

export default function NbaError({ error, retry }: Readonly<{ error: unknown; retry: () => void }>) {
  return <RouteErrorBoundary sport="NBA" error={error} retry={retry} />;
}
