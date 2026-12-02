"use client";

import { RouteErrorBoundary } from "@/app/components/RouteErrorBoundary";

export default function CfbError({ error, retry }: Readonly<{ error: unknown; retry: () => void }>) {
  return <RouteErrorBoundary sport="CFB" error={error} retry={retry} />;
}
