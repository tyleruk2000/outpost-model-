import { fireEvent, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { renderWithApp } from "../../test/render";
import { AttentionRelationships, FeedForwardRelationships } from "./TinyRelationships";
import type { Trace } from "./types";

const trace: Trace = {step:1,run_id:"a",revision:"b",source_revision:"a",weight_bytes:0,optimiser_bytes:0,activation_bytes:0,parameters:{},inputs:[0,1],vocabulary:["a","b"],forward:{
  excluded:{shape:[1,1,2,2],values:[0,1,0,0]},
  queries_keys_values:{shape:[1,2,3],values:[0,0,2,0,0,4]},
  weighted_values:{shape:[1,2,1],values:[2,3.5]},
  mlp_input:{shape:[1,2,1],values:[1,2]},
  mlp_activation:{shape:[1,2,2],values:[3,4,5,6]},
  mlp_output:{shape:[1,2,1],values:[7,8]},
}};
it("uses actual token-labelled attention and its saved mask, and shows the weighted operands", () => {
  const select=vi.fn();
  renderWithApp(<AttentionRelationships trace={trace} tensor={{shape:[1,1,2,2],values:[1,0,.25,.75]}} query={1} selectedKey={0} select={select}/>);
  fireEvent.click(screen.getByRole("button",{name:'Position 1 "a" from position 2 "b": blocked'}));
  expect(select).toHaveBeenCalledWith(0,1);
  fireEvent.click(screen.getByText("How the percentages become one output number"));
  expect(screen.getByText(/Recorded mixture: 3.5/)).toBeInTheDocument();
});
it("selects an actual feed-forward value by keyboard", () => {
  renderWithApp(<FeedForwardRelationships trace={trace} position={1}/>);
  expect(screen.getByRole("heading", {name:/1 → 2 → 1/})).toBeInTheDocument();
  fireEvent.keyDown(screen.getByRole("button", {name:"After GELU column 1: 6"}),{key:"Enter"});
  expect(screen.getByText("After GELU · column 1")).toBeInTheDocument();
});

it("does not turn a missing input position into a vocabulary ID", () => {
  renderWithApp(<AttentionRelationships trace={{...trace,inputs:undefined}} tensor={{shape:[1,1,2,2],values:[1,0,.25,.75]}} query={1} selectedKey={0} select={()=>{}}/>);
  expect(screen.getByRole("heading",{name:/Which pieces contribute information to Piece unavailable/})).toBeVisible();
});
