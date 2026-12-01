"use client";

import { useState } from "react";
import { useSearchParams } from "next/navigation";
import { Card } from "@/app/components/Card";
import { Input } from "@/app/components/Input";
import { SectionTitle } from "@/app/components/Typography";
import type { NBAFirstBasketPick } from "@/app/types/types";
import { FirstBasketTable } from "./FirstBasketTable";

function isEditableBankroll(value: string): boolean {
  const parsed = Number(value);
  return value === "." || (/^\d*\.?\d*$/.test(value) && Number.isFinite(parsed));
}

function displayBankroll(value: string): string {
  if (isEditableBankroll(value)) return value;
  const amount = Number(value);
  return Number.isFinite(amount) && amount >= 0 ? String(amount) : "0";
}

export function NbaModelClient({ picks }: { picks: NBAFirstBasketPick[] }) {
  const searchParams = useSearchParams();
  const rawBankroll = searchParams.get("bankroll") ?? "0";
  const [inputValue, setInputValue] = useState(() => displayBankroll(rawBankroll));
  const [observedBankroll, setObservedBankroll] = useState(rawBankroll);
  if (observedBankroll !== rawBankroll) {
    setObservedBankroll(rawBankroll);
    // The router can finish an older transition after a newer keystroke has updated the URL.
    const currentBankroll = new URL(window.location.href).searchParams.get("bankroll") ?? "0";
    if (currentBankroll === rawBankroll) setInputValue(displayBankroll(rawBankroll));
  }
  const bankroll = Number(inputValue) || 0;
  if (picks.length === 0) return <div>No data available</div>;

  return (
    <main className="mx-auto flex w-full max-w-7xl flex-col gap-5 px-4 py-8 pb-20 sm:px-6 lg:px-8">
      <header>
        <p className="text-sm font-semibold text-[var(--accent)]">NBA model</p>
        <h1 className="mt-1 text-3xl font-bold tracking-tight text-[var(--ink)] sm:text-4xl">First basket picks</h1>
        <p className="mt-2 text-sm text-[var(--muted)]">Size suggested bets using your current bankroll.</p>
      </header>
      <Card className="max-w-md" title="Bankroll">
        <Input
          type="text"
          aria-label="Bankroll"
          inputMode="decimal"
          pattern="[0-9]*[.]?[0-9]*"
          value={inputValue}
          onChange={(value) => {
            const rawValue = String(value);
            if (!isEditableBankroll(rawValue)) return;
            setInputValue(rawValue);
            const url = new URL(window.location.href);
            url.searchParams.set("bankroll", rawValue);
            window.history.replaceState(null, "", url);
          }}
        />
      </Card>
      <SectionTitle>Current picks</SectionTitle>
      <FirstBasketTable data={picks} bankroll={bankroll} />
    </main>
  );
}
