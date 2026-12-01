import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { Table } from "@/app/components/Table";

it("sorts with the keyboard and announces the direction", async () => {
  const user = userEvent.setup();
  render(<Table columns={[{ accessorKey: "name", header: "Player" }]} data={[{ name: "Zoe" }, { name: "Amy" }]} />);
  const sort = screen.getByRole("button", { name: "Player" });
  sort.focus();
  await user.keyboard("{Enter}");
  expect(screen.getByRole("columnheader")).toHaveAttribute("aria-sort", "ascending");
  expect(within(screen.getAllByRole("row")[1]).getByRole("cell")).toHaveTextContent("Amy");
  await user.keyboard(" ");
  expect(screen.getByRole("columnheader")).toHaveAttribute("aria-sort", "descending");
  expect(within(screen.getAllByRole("row")[1]).getByRole("cell")).toHaveTextContent("Zoe");
});
