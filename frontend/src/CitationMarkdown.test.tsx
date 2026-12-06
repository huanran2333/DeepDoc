// @vitest-environment jsdom
import { ChakraProvider } from "@chakra-ui/react";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { CitationMarkdown } from "./CitationMarkdown";
import { system } from "./theme";

afterEach(cleanup);

it("opens only citations mapped by the current answer", () => {
  const open = vi.fn();
  render(<ChakraProvider value={system}><CitationMarkdown
    text="Fact [2]. Unknown [5]. Legacy [aaaaaaaaaaaaaaaa:1]. `code [2]`."
    citationRefs={{ "[2]": "evidence-b", "[aaaaaaaaaaaaaaaa:1]": "evidence-old" }}
    onEvidence={open} /></ChakraProvider>);
  fireEvent.click(screen.getByRole("button", { name: "查看引用 2" }));
  expect(open).toHaveBeenCalledWith("evidence-b");
  fireEvent.click(screen.getByRole("button", { name: "查看引用 1" }));
  expect(open).toHaveBeenCalledWith("evidence-old");
  expect(screen.queryByRole("button", { name: "查看引用 5" })).toBeNull();
  expect(screen.getByText("code [2]", { selector: "code" })).toBeTruthy();
});
