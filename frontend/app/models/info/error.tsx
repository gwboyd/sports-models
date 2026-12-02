"use client";

import { RouteErrorBoundary } from "@/app/components/RouteErrorBoundary";

export default function InfoError({ error, retry }: Readonly<{ error: unknown; retry: () => void }>) {
  return <RouteErrorBoundary sport="Info" error={error} retry={retry} />;
}
