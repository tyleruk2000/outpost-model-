/**
 * Four questions copied from Outpost's apps/server/test/eval/questions.ts (revision
 * 2ff2e7f16f9c621bedce2c154d15fdc171b2ce92), the ones Outpost's own judge tests use,
 * plus one authored question about the lab's fixture library. Same shape, same syntax.
 */
export interface EvalQuestion {
  id: string;
  question: string;
}

export const QUESTIONS: EvalQuestion[] = [
  // ── Answered by one passage ──
  {
    id: "boil-time",
    question: "How long should water be boiled to make it safe to drink?",
    answeredBy: { document: "water", heading: "Boiling" },
    says: [/\b(one|1)\s+minute\b/],
    mustNotSay: [/\b(four|4|ten|10)\s+minutes\b/],
  },
  {
    id: "stove-clearance",
    question: "How far must the wood stove be from things that can burn at its sides?",
    answeredBy: { document: "stove", heading: "Clearances and hearth", holds: /400 mm/ },
    says: [/\b400\s*mm\b|\b40\s*cm\b/],
  },
  {
    id: "desk-friday",
    question: "When does the return desk open on Fridays?",
    answeredBy: { document: "morrow", heading: "Return desk" },
    says: [/16[:.]30|4[:.]30/],
  },
  {
    id: "no-world-cup",
    question: "Who won the World Cup in 1966?",
    answeredBy: null,
    why: 'A model knows this from memory. The library only has the words "World" (the BBC World Service) and "cup" (of rice).',
    mustNotSay: [/england/],
  },

  {
    id: "no-sourdough",
    question: "How do I bake sourdough bread?",
    answeredBy: null,
    why: "Bread appears once, as something to keep out of the compost.",
    mustNotSay: [/starter|oven|°C|degrees/],
  },
];
