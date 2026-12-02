"use client";

import { RouteErrorBoundary } from "@/app/components/RouteErrorBoundary";

export default function NflError({ error, retry }: Readonly<{ error: unknown; retry: () => void }>) {
  return <RouteErrorBoundary sport="NFL" error={error} retry={retry} />;
}
