# Tool use and agents

[Real-world AI systems](README.md)

A tool is a program the application can run using structured inputs.
A model can suggest a tool and its arguments. The application decides
whether it is allowed to run, runs the function and passes the result
back. An agent is one way to let a model choose what to do next in a
loop. A fixed workflow can use a model too, with the application choosing
the sequence. Use a direct lookup for a known item and date if the app
already has those fields. [Anthropic's workflow and agent patterns](https://www.anthropic.com/research/building-effective-agents)

## Follow a bounded tool loop

```mermaid
flowchart TD
  accTitle: The application controls a tool-call loop
  accDescr: A model can finish or request a tool. The app checks permissions, arguments and its budget, then returns a result as context for the next model call. Refusals and limits end or constrain the loop.
  A[Question and available tool descriptions] --> B[Ask model what comes next]
  B --> C{Reply or tool request}
  C --> D[Return and record final reply]
  C --> E[Validate tool, arguments and remaining budget]
  E --> F[Run permitted function]
  E --> G[Return refusal or finish]
  F --> H[Add structured result to context]
  H --> B
```

1. The user asks “Is the PX-17 available this Saturday?” The app
   supplies a description of `check_availability`, which takes an item
   ID and date. The app resolves “this Saturday” using its own known local
   date or asks a clarifying question when date intent is uncertain.
2. The model requests `check_availability` with a concrete date and item
   ID. The host checks the tool's name, argument shape, permissions and
   whether the requested date is within the allowed range.
3. The function reads the authoritative register. Its response might be
   `available: false` with a time at which it was checked. If this is a
   multi-user app, it can reveal availability without exposing the
   identity of another borrower.
4. The app adds the structured result, including the tool call's
   identity and result status, to the next model request. The model can
   now say it is booked or ask about an alternative. Save the
   application's own outcome so you can compare what the tool said
   with what the model reported.
5. Stop when the model returns the final answer or the round, time or
   output budget is spent. Treat a timeout, an empty result and a valid
   “unavailable” value as three different states.
   [Ollama's tool-calling messages](https://docs.ollama.com/capabilities/tool-calling)

Use a bounded retry for a transient read failure if the user still
needs the result and enough time remains. Retain the original
deadline, pass through cancellation and report when attempts are spent.
Track a repeat call by its tool name and normalised arguments so the
model cannot keep requesting the same failed lookup indefinitely.
A deadline alone gives a poor explanation when a model repeatedly
asks for an unknown tool. Validate before each call and classify failures
so your experiment can count them.

The complete Python examples below run in a local Terminal using Python 3's
standard library. They need no Model lab server, model download or extra
packages. Their inputs are written in the programme so you can change them.
The agent examples exercise host-side rules with scripted proposals; they do
not call a language model.

Start in any folder. In **Terminal**, make a fresh folder for these examples:

```sh
modellab_example="$(mktemp -d)"
printf 'Save the example files in: %s\n' "$modellab_example"
```

Keep this Terminal open. In your text editor, create the named `.py` file in
that printed folder and paste the complete Python block into it. The shell
command after each programme runs that file. The shell command and the Python
programme belong in different places.

**Run outside the lab.** Copy this Python 3 model of the host loop.
A scripted list stands in for model responses, and a dictionary stands
in for the borrowing register. The loop counts proposals against a
small round budget and only the permitted, valid read can consult the
register.

**In your editor:** save this complete programme as `read_only_host.py` in the
folder printed above.

```python
register = {("PX-17", "2026-12-05"): False}
proposals = [
    ("reserve", ("PX-17", "2026-12-05")),
    ("check_availability", ("PX-17", "2026-12-05")),
    ("check_availability", ("PX-17", "2026-12-05")),
]
seen = set()
for name, args in proposals[:3]:
    if name != "check_availability" or args not in register:
        print("refused or unknown")
    elif (name, args) in seen:
        print("duplicate")
    else:
        seen.add((name, args))
        print("available:", register[args])
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/read_only_host.py"
```

The output is one refusal, `available: False`, then one duplicate.
Switch the first proposal to a valid read and observe which later
requests are duplicates. This tiny loop has a fixed argument vocabulary
for its fixture. A real host validates typed data and treats unknown
items and policy refusals distinctly. Try the streaming tool-calling
example from Ollama's documentation with a locally installed compatible
model if you want to inspect real tool-call messages.
[Ollama tool-calling example](https://docs.ollama.com/capabilities/tool-calling)

## Route first when the job is predictable

```mermaid
flowchart TD
  accTitle: A router selects the smallest applicable workflow
  accDescr: Requests about a written rule go to search, current availability goes to a read-only register, and an ambiguous request goes back to the person for clarification.
  A[User request] --> B{Which job is needed}
  B --> C[Find a written rule]
  B --> D[Read current availability]
  B --> E[Ask a clarifying question]
  C --> F[Return a source or cited answer]
  D --> G[Return a timestamped result]
```

For “Where does the manual say to store it?”, send the query to
document search. For “Is PX-17 free on Saturday?”, send item and date
to the inventory workflow. For “Can I get it then?” with no single
clear referent, ask a question. A router may be a set of rules, a
classifier or a model returning an allowed label. Treat that label as
a choice of workflow, and check access inside the workflow.

Use routing when distinct jobs need distinct data or response formats.
Do not require a classifier if the person already picked a search tab
or a lookup button. Measure a confusion matrix, which counts expected
and chosen routes at their intersections, and score end-to-end outcomes
after routing. An always-search baseline may look good in a corpus
dominated by manual questions and still fail every current-stock case.
[Routing workflow source](https://www.anthropic.com/research/building-effective-agents#building-blocks-workflows-and-agents)

## When a task needs a plan and approval

```mermaid
flowchart TD
  accTitle: Check a plan before side effects
  accDescr: Prepare and validate an ordered plan. Read-only steps gather evidence. A proposed change waits for approval of its exact details before execution.
  A[Goal with several steps] --> B[Make and validate a plan]
  B --> C[Run read-only steps]
  C --> D[Show exact proposed change]
  D --> E{Person approves}
  E --> F[Recheck state and apply once]
  E --> G[Stop with the draft]
  F --> H[Record result]
```

Suppose the user wants a list of suitable tools for a Saturday session
and asks to reserve one. The plan can look up the requested task in
manuals, check availability of the candidates, then propose one booking.
Represent each step with the required inputs, dependencies and allowed
action. Validate each before executing it. If the first lookup comes
back empty, report that instead of silently jumping to a booking.

An approval screen should name the exact tool, date, duration and effect.
Associate permission with those exact values and an expiry. If availability
changes or a different item becomes preferable, show the new proposal.
For a write, use an application-level idempotency key that binds retries
to the same authorised operation and examine the operation's stored
result before repeating a request whose outcome is unknown. Test rejection,
expiry, changed arguments, concurrent bookings and loss of the final
response. Measure whether every completed write had the right approval
and whether each approved write applied at most once.

**Run outside the lab.** Save this in `approval_demo.py` and run it
with Python 3. The approvals stand for exact proposals a person has
already confirmed. Time comes from the test clock and the member
identity stands for a signed-in user. Each request asks to reserve
one tool on one day.

**In your editor:** save this complete programme as `approval_demo.py` in the
folder printed above.

```python
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Booking:
    member: str
    item: str
    day: str
    hours: int

proposal = Booking("alex", "PX-17", "2026-12-05", 2)
approvals = {
    "expired-1": (proposal, 3),
    "reserve-1": (proposal, 10),
    "reserve-2": (proposal, 10),
}
completed = {}

def reserve(operation, requested, now):
    if operation in completed:
        saved, receipt = completed[operation]
        return receipt if requested == saved else "Refused: operation changed."

    approval = approvals.get(operation)
    if approval is None:
        return "Refused: no approval."
    authorised, expiry = approval
    if requested != authorised:
        return "Refused: proposal changed."
    if now >= expiry:
        return "Refused: approval expired."
    for saved, _ in completed.values():
        if (saved.item, saved.day) == (requested.item, requested.day):
            return "Refused: tool already booked for that day."

    receipt = f"Booked {requested.item} for {requested.day}."
    completed[operation] = (requested, receipt)
    return receipt

print(reserve("unapproved", proposal, now=1))
print(reserve("reserve-1", replace(proposal, hours=4), now=2))
print(reserve("expired-1", proposal, now=3))
first = reserve("reserve-1", proposal, now=4)
print(first)
print(reserve("reserve-2", proposal, now=5))
replayed = reserve("reserve-1", proposal, now=12)
print(replayed)
print("Bookings:", len(completed))
assert first == replayed == "Booked PX-17 for 2026-12-05."
assert len(completed) == 1
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/approval_demo.py"
```

When you have finished this chapter's local Python examples, delete the
printed temporary folder in your file manager. Keep it if you want to edit and
repeat the programmes; closing Terminal only forgets the folder variable.

The first three requests are refused because there is no approval, the
hours changed, and the approval expired. The valid request makes a
booking. A separately approved request for the same tool and day is
refused because the tool is now booked. The identical replay of the
valid request still shows its recorded receipt after the original
approval expires. There is one booking at the end.

This process keeps approvals, bookings and receipts in memory.
A real app should derive the member from its signed-in session,
store approvals in trusted state and make the availability check,
booking and replay record one protected database operation. Use a
booking constraint to handle concurrent requests and preserve the
receipt across restarts.

Plan-and-execute is an option when several dependent steps need inspection
or can lead to an effect. For a routine two-step job, a fixed workflow
or even a direct form is simpler to verify. Assess task success, tool
errors and time against that baseline. This design is an illustration
for the fictional lending library. Outpost chat's tools in the inspected
code are read-only.
[Outpost's read-only tool tests](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/tools-readonly.test.ts)

## Give memory a source, an owner and a lifetime

Current turn state holds the tool results and steps needed for the
next call. Conversation history holds exchanges for the UI and provides
a selectable portion for later prompts. Durable application state such
as a reservation belongs in the application database. Record a tool
result's source and lookup time before reusing it. Prefer re-reading
availability when it could have changed. When copying facts from
long-term memory into a new conversation, check user scope, relevance,
age and deletion rules. Summaries may drop a qualifier. Compare
a summary against the underlying messages before relying on it.

**Run outside the lab.** Outpost Chat can offer local read-only tools
when enabled for a compatible Ollama model and the conversation is
eligible. Try a question about one of the enabled data areas in a
separate offline installation. Open **Looked at** to see what the answer
used. Its loop limits a reply to four tool rounds and up to three
executed calls per round, with a separate budget for tool-result
characters. After the round limit it asks for an answer without offering
more tools. Successful results can be numbered as sources. For history,
it sends recent exchanges that fit and leaves out older ones. Scoped
conversations about one item do not offer these tools.
[Outpost's tool settings and history](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/ai.md#looking-things-up-in-outpost) ·
[Outpost chat tool limits](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/tools.ts) ·
[Outpost history source](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/context.ts)

**In this lab.** The [Agents lab](http://127.0.0.1:8321/agents) runs a fixed workflow, a
tool-use loop, ReAct and plan-then-execute on the same task with an installed local model,
and shows the context of every call.

**Try in this lab.** Start an isolated [Outpost recorder](http://127.0.0.1:8321/recorder) session with tools enabled and a model that supports them. Look for tool definitions, a requested call and a result in the next request. Record which of these actually occurred. [Follow a tool round](../outpost-recorder.md#follow-a-tool-round)
