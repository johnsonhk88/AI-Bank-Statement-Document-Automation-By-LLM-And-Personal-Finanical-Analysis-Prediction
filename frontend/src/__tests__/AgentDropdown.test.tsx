import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import AgentDropdown from "../components/AgentDropdown";

describe("AgentDropdown", () => {
  it("renders pipeline, crewai, and deep-agents enabled; hermes disabled", () => {
    render(<AgentDropdown value="pipeline" onChange={() => {}} />);

    const options = screen.getAllByRole("option");
    expect(options).toHaveLength(4);

    expect((options[0] as HTMLOptionElement).value).toBe("pipeline");
    expect((options[0] as HTMLOptionElement).disabled).toBe(false);

    expect((options[1] as HTMLOptionElement).value).toBe("crewai");
    expect((options[1] as HTMLOptionElement).disabled).toBe(false);

    expect((options[2] as HTMLOptionElement).value).toBe("deep-agents");
    expect((options[2] as HTMLOptionElement).disabled).toBe(false);

    expect((options[3] as HTMLOptionElement).value).toBe("hermes");
    expect((options[3] as HTMLOptionElement).disabled).toBe(true);
  });
});
