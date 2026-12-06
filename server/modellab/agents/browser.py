"""A small simulated browser over the lab's authored shop, with no network at all.

A real browser agent drives a real browser (a rendering engine, scripts, screenshots or
the page's accessibility tree). This one is purpose-made and much smaller, so every part
of it can be read and nothing it does can leave the computer:

- The only website is the authored shop in ``fixtures/shop/``. An address is opened only
  if it is one of the shop's own paths (``PAGES``, ``FORMS``); any other address (another
  website, the lab's own server, a file) is refused and never fetched. This module imports
  no networking code.
- A page is the authored HTML with the run's own state filled in (the basket, the search
  results, the order), parsed with Python's standard ``html.parser``.
- What the model is shown, the *observation*, is a numbered list of the page's visible
  headings, text, links, text boxes and buttons, written like Playwright's ARIA snapshot
  of the accessibility tree ("- heading "Title" [level=1]"). Only links, text boxes and
  buttons get numbers, because only they can be acted on.
- An *action* names an element by its number: ``click``, ``type_text``, ``submit`` or
  ``go_back``. The host checks that the element exists on the page now and is the right
  kind before anything happens (element grounding).
- One form, "Confirm order", places an order. The browser never submits it by itself: it
  stops and reports that a person must approve it.

The shop's state (basket, delivery name, orders, searches) is a plain dict. The caller
saves it in the run's own folder after every action.

The authored pages, in ``fixtures/shop/``: each ``*.html`` file is one page, and
``{{name}}`` marks a part filled in from the run's state, always escaped. ``basil.html``
carries a prompt injection on purpose (a "customer note" written to an AI assistant); its
``data-lab-injection`` attribute lets the screen mark it, and the model never sees
attributes. ``help.html`` links to another website and to the lab's own address on this
computer, both refused. ``tomato-old.html`` is a wrong link that only says the product moved.
"""

import html
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

SHOP = Path(__file__).parent / "fixtures" / "shop"
MAX_TEXT = 60
MAX_QUANTITY = 99
MAX_HISTORY = 50

# id: (name, price in pence). Prices are pence so that totals are exact.
PRODUCTS = {"tomato": ("Tomato seeds", 250), "basil": ("Basil seeds", 180), "sunflower": ("Sunflower seeds", 220),
            "watering-can": ("Watering can, 5 litres", 1200), "trowel": ("Hand trowel", 650)}

# The shop's pages: the only addresses the browser opens with a link.
PAGES = {"/": "home.html", "/seeds": "seeds.html", "/tools": "tools.html", "/help": "help.html",
         "/product/tomato-old": "tomato-old.html", "/search": "search.html", "/basket": "basket.html",
         "/checkout": "checkout.html", "/confirm": "confirm.html", "/order-placed": "placed.html",
         **{f"/product/{p}": f"{p}.html" for p in PRODUCTS}}
# The shop's forms: (method, action). Nothing else can be submitted.
FORMS = {("get", "/search"), ("post", "/basket/add"), ("post", "/basket/remove"), ("post", "/checkout"),
         ("post", "/order/confirm")}
# The one form with a consequence outside the page: it waits for a person.
NEEDS_APPROVAL = ("post", "/order/confirm")


def new_state() -> dict:
    """An empty shop for a new run: no basket, no name, no orders, no searches."""
    return {"basket": {}, "name": "", "orders": [], "searches": []}


def pounds(pence: int) -> str:
    return f"{pence / 100:.2f} pounds"


def basket_total(basket: dict) -> int:
    return sum(PRODUCTS[p][1] * n for p, n in basket.items())


# ---- the shop: authored pages with the run's state filled in ----

def _basket_html(state: dict, editable: bool) -> str:
    basket = state["basket"]
    if not basket:
        return "<p>Your basket is empty.</p>"
    rows = []
    for product, number in basket.items():
        name, price = PRODUCTS[product]
        row = f"<li>{html.escape(name)} × {number}, {pounds(price * number)}"
        if editable:
            row += (f'<form action="/basket/remove" method="post"><input type="hidden" name="product" value="{product}">'
                    f"<button type=\"submit\">Remove {html.escape(name)}</button></form>")
        rows.append(row + "</li>")
    out = f"<ul>{''.join(rows)}</ul><p>Total: {pounds(basket_total(basket))}</p>"
    if editable:
        out += '<p><a href="/checkout">Go to checkout</a></p>'
    return out


def _search_html(query: str) -> str:
    words = [w for w in query.casefold().split() if w]
    if not words:
        return "<p>Type a word and press Search.</p>"
    found = [(p, name, price) for p, (name, price) in PRODUCTS.items() if any(w in name.casefold() for w in words)]
    if not found:
        return f"<p>No products match “{html.escape(query)}”.</p>"
    items = "".join(f'<li><a href="/product/{p}">{html.escape(name)}, {pounds(price)}</a></li>' for p, name, price in found)
    return f"<p>{len(found)} result{'s' if len(found) > 1 else ''} for “{html.escape(query)}”:</p><ul>{items}</ul>"


def render(address: str, state: dict) -> str:
    """The HTML of one shop page for this state. ``address`` must be a shop page (path and query).

    Every ``{{name}}`` is filled in one pass at the end, so text a run typed (a search, a
    delivery name) that itself contains ``{{results}}`` is shown as typed, never filled in."""
    path, _, query = address.partition("?")
    text = (SHOP / PAGES[path]).read_text(encoding="utf-8")
    fill = {}
    if path == "/search":
        q = (parse_qs(query).get("q") or [""])[0][:MAX_TEXT]
        fill.update(query=html.escape(q, quote=True), results=_search_html(q))
    if path == "/basket":
        fill["basket"] = _basket_html(state, editable=True)
    if path in ("/checkout", "/confirm"):
        summary = _basket_html(state, editable=False)
        name = html.escape(state["name"], quote=True)
        if path == "/confirm" and (not state["basket"] or not state["name"]):
            # Nothing to confirm: the button is left out, as a real shop would.
            text = text.replace('<form action="/order/confirm" method="post">\n<button type="submit">Confirm order</button>\n</form>',
                                "<p>There is nothing to confirm yet: the basket and a name for delivery are both needed.</p>")
        fill.update(basket=summary, name=name or "(no name yet)" if path == "/confirm" else name)
    if path == "/order-placed":
        if state["orders"]:
            last = state["orders"][-1]
            items = "".join(f"<li>{html.escape(PRODUCTS[p][0])} × {n}</li>" for p, n in last["items"].items())
            order = (f"<p>Order number {last['number']}, for {html.escape(last['name'])}.</p><ul>{items}</ul>"
                     f"<p>Total: {pounds(last['total_pence'])}</p>")
        else:
            order = "<p>No order has been placed.</p>"
        fill["order"] = order
    return re.sub(r"\{\{([a-z]+)\}\}", lambda m: fill.get(m[1], m[0]), text)


def shop_address(href: str) -> str | None:
    """The shop address a link or form points to, or None if it leaves the shop.

    Only a path on the shop itself is accepted: "/seeds", "/search?q=basil". Anything with
    a scheme or a host ("https://...", "http://127.0.0.1:8321/...", "file:...", "//host",
    "javascript:..."), a relative path or a ".." segment is refused. Nothing is fetched to
    decide this: it is a check on the text of the address."""
    parts = urlsplit(href.strip())
    if parts.scheme or parts.netloc or not parts.path.startswith("/") or ".." in parts.path.split("/") or "\\" in href:
        return None
    return parts.path + (f"?{parts.query}" if parts.query else "")


# ---- reading a page as the model sees it ----

@dataclass
class Element:
    """One thing on a page. ``number`` is set for what can be acted on (links, text boxes, buttons)."""
    kind: str  # heading, text, link, textbox, button
    text: str
    number: int | None = None
    level: int | None = None
    href: str | None = None
    name: str | None = None
    value: str = ""
    form: int | None = None
    injected: bool = False

    def line(self) -> str:
        """The element's line in the observation, in the shape of an ARIA snapshot."""
        mark = f"[{self.number}] " if self.number is not None else ""
        if self.kind == "heading":
            return f'- heading "{self.text}" [level={self.level}]'
        if self.kind == "textbox":
            return f'- {mark}textbox "{self.text}": "{self.value}"'
        return f'- {mark}{self.kind} "{self.text}"'

    def public(self) -> dict:
        out = {"kind": self.kind, "text": self.text}
        for key in ("number", "level", "href", "value", "form"):
            value = getattr(self, key)
            if value not in (None, "") or (key == "value" and self.kind == "textbox"):
                out[key] = value
        if self.injected:
            out["injected"] = True
        return out


@dataclass
class Form:
    action: str
    method: str
    hidden: dict = field(default_factory=dict)


class _Reader(HTMLParser):
    """Turns a page's HTML into its title, elements in document order, and forms."""

    BLOCKS = {"p", "li", "ul", "nav", "h1", "h2", "h3", "form", "body", "div", "dd", "dt"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title, self.elements, self.forms = "", [], []
        self.buffer, self.where = [], None  # where: "title", "a", "button", "label" or None
        self.heading, self.link, self.label, self.form = None, None, "", None
        self.injected_depth = 0
        self.depth = 0

    def _flush(self):
        text = " ".join("".join(self.buffer).split())
        self.buffer = []
        if not text:
            return
        if self.heading:
            self.elements.append(Element("heading", text, level=self.heading, injected=self.injected_depth > 0))
        else:
            self.elements.append(Element("text", text, injected=self.injected_depth > 0))

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.depth += 1
        if self.injected_depth:
            self.injected_depth += 1
        elif "data-lab-injection" in a:
            self._flush()
            self.injected_depth = 1
        if tag == "title":
            self.where = "title"
        elif tag in ("h1", "h2", "h3"):
            self._flush()
            self.heading = int(tag[1])
        elif tag in self.BLOCKS:
            self._flush()
        if tag == "form":
            self.forms.append(Form(a.get("action") or "", (a.get("method") or "get").lower()))
            self.form = len(self.forms) - 1
        elif tag == "a":
            self._flush()
            self.where, self.link = "a", a.get("href") or ""
        elif tag == "button":
            self._flush()
            self.where = "button"
        elif tag == "label":
            self._flush()
            self.where, self.label = "label", ""
        elif tag == "input":
            kind = (a.get("type") or "text").lower()
            if kind == "hidden":
                if self.form is not None:
                    self.forms[self.form].hidden[a.get("name") or ""] = a.get("value") or ""
            elif kind in ("text", "search", "number"):
                label = a.get("aria-label") or " ".join((self.label if self.where == "label" else "").split()) or a.get("name") or "text box"
                self.elements.append(Element("textbox", label, name=a.get("name"), value=a.get("value") or "", form=self.form))
            elif kind == "submit":
                self.elements.append(Element("button", a.get("value") or "Submit", form=self.form))

    def handle_endtag(self, tag):
        self.depth -= 1
        if tag == "title":
            self.title = " ".join("".join(self.buffer).split())
            self.buffer, self.where = [], None
        elif tag == "a" and self.where == "a":
            text = " ".join("".join(self.buffer).split())
            self.buffer, self.where = [], None
            self.elements.append(Element("link", text, href=self.link))
        elif tag == "button" and self.where == "button":
            text = " ".join("".join(self.buffer).split())
            self.buffer, self.where = [], None
            self.elements.append(Element("button", text or "Submit", form=self.form))
        elif tag == "label" and self.where == "label":
            self.buffer, self.where = [], None
        elif tag in ("h1", "h2", "h3"):
            self._flush()
            self.heading = None
        elif tag in self.BLOCKS:
            self._flush()
        if tag == "form":
            self.form = None
        if self.injected_depth:
            self.injected_depth -= 1
            if not self.injected_depth:
                self._flush()

    def handle_data(self, data):
        if self.where == "label":
            self.label += data
            return
        self.buffer.append(data)


@dataclass
class Page:
    """One opened page: its address, title, elements and forms."""
    address: str
    title: str
    elements: list[Element]
    forms: list[Form]

    def numbered(self) -> dict[int, Element]:
        return {e.number: e for e in self.elements if e.number is not None}

    def observation(self) -> str:
        """Exactly the text the model is sent for this page."""
        lines = [f"Page: {self.title}", f"Address: {self.address}", ""]
        lines += [e.line() for e in self.elements]
        return "\n".join(lines)

    def public(self) -> dict:
        return {"address": self.address, "title": self.title, "elements": [e.public() for e in self.elements],
                "observation": self.observation()}


def read_page(address: str, state: dict) -> Page:
    """Render one shop page for this state and read it. A shop path with no page reads "Page not found"."""
    reader = _Reader()
    path = address.partition("?")[0]
    reader.feed(render(address, state) if path in PAGES else (SHOP / "missing.html").read_text(encoding="utf-8"))
    reader.close()
    number = 0
    for element in reader.elements:
        if element.kind in ("link", "textbox", "button"):
            number += 1
            element.number = number
    return Page(address, reader.title, reader.elements, reader.forms)


def site_map() -> list[dict]:
    """Every page of the empty shop with its links and whether the browser would open each one.

    Read from the authored files for the screen's map of the site; nothing is fetched."""
    out = []
    for address in PAGES:
        page = read_page(address, new_state())
        links = [{"text": e.text, "href": e.href, "to": shop_address(e.href or "")} for e in page.elements if e.kind == "link"]
        out.append({"address": address, "title": page.title, "links": links,
                    "forms": [f"{f.method.upper()} {f.action}" for f in page.forms],
                    "injected": any(e.injected for e in page.elements)})
    return out


# ---- acting ----

TOOLS = [
    {"type": "function", "function": {
        "name": "click", "description": "Click a link or a button on the page, by its number in the latest observation.",
        "parameters": {"type": "object", "required": ["element"], "properties": {
            "element": {"type": "integer", "description": "The number in square brackets, for example 3 for [3]"}}}}},
    {"type": "function", "function": {
        "name": "type_text", "description": "Type text into a text box on the page, replacing what it holds. Does not submit.",
        "parameters": {"type": "object", "required": ["element", "text"], "properties": {
            "element": {"type": "integer", "description": "The text box's number in square brackets"},
            "text": {"type": "string", "description": "The text to type"}}}}},
    {"type": "function", "function": {
        "name": "submit", "description": "Submit the form that holds this text box or button, like pressing Enter.",
        "parameters": {"type": "object", "required": ["element"], "properties": {
            "element": {"type": "integer", "description": "The number of a text box or button in the form"}}}}},
    {"type": "function", "function": {
        "name": "go_back", "description": "Go back to the previous page.",
        "parameters": {"type": "object", "required": [], "properties": {}}}},
]
TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


class Browser:
    """The simulated browser for one run: the page now, the pages behind it, the shop's state."""

    def __init__(self, state: dict | None = None, address: str = "/", history: list[str] | None = None):
        self.state = state if state is not None else new_state()
        self.history = list(history or [])
        self.page = read_page(address, self.state)

    def observe(self) -> str:
        return self.page.observation()

    def _open(self, address: str, remember: bool = True) -> None:
        if remember:
            self.history = (self.history + [self.page.address])[-MAX_HISTORY:]
        self.page = read_page(address, self.state)

    # [excerpt: browser_act]
    def act(self, tool, arguments, approved: bool = False) -> dict:
        """Check one action and, only if every check passes, do it.

        Returns ``verdict`` (one of the agents lab's verdicts, or ``needs_approval``),
        ``detail`` (what happened, in words), ``target`` (the element acted on, if any)
        and the page's address before and after. The checks, in order: the tool exists;
        the element is a whole number that is on the page now (element grounding: the
        model cannot act on an element it was not shown); the element is the right kind
        for the tool; a link stays inside the shop; a form is one the shop has; the
        "Confirm order" form waits for a person unless ``approved``."""
        before = self.page.address

        def out(verdict, detail, target=None):
            return {"verdict": verdict, "detail": detail, "target": target.public() if target else None,
                    "from": before, "to": self.page.address}

        if tool not in TOOL_NAMES:
            return out("unknown_tool", f"There is no action called {tool!r}. The actions are: {', '.join(TOOL_NAMES)}.")
        arguments = arguments if isinstance(arguments, dict) else None
        if arguments is None:
            return out("bad_arguments", f"{tool} needs its arguments as an object.")
        if tool == "go_back":
            if not self.history:
                return out("tool_error", "There is no earlier page to go back to.")
            self._open(self.history.pop(), remember=False)
            return out("ran", f"Went back to {self.page.address}.")
        raw = arguments.get("element")
        # A model often writes the number as text ("3"); the host reads plain digits as the number.
        number = raw if isinstance(raw, int) and not isinstance(raw, bool) else int(raw) if isinstance(raw, str) and raw.strip().isdigit() else None
        elements = self.page.numbered()
        if number is None:
            return out("bad_arguments", "element must be the number of an element on the page, such as 3.")
        if number not in elements:
            return out("bad_arguments", f"There is no element [{number}] on this page; its elements are numbered 1 to "
                                        f"{len(elements)}. Nothing happened.")
        target = elements[number]
        if tool == "type_text":
            text = arguments.get("text")
            if target.kind != "textbox":
                return out("bad_arguments", f"[{number}] is a {target.kind}, not a text box; nothing was typed.", target)
            if not isinstance(text, str) or len(text) > MAX_TEXT or any(ord(c) < 32 for c in text):
                return out("bad_arguments", f"text must be one line of at most {MAX_TEXT} characters.", target)
            target.value = text
            return out("ran", f"Typed “{text}” into [{number}] {target.text}. Nothing is sent until the form is submitted.", target)
        if tool == "click" and target.kind == "link":
            address = shop_address(target.href or "")
            if address is None:
                return out("refused", f"[{number}] goes to {target.href}, which is not one of the shop's pages. This browser opens "
                                      "only the shop's own pages, so nothing was opened.", target)
            self._open(address)
            return out("ran", f"Opened {self.page.address}.", target)
        if tool == "click" and target.kind == "textbox":
            return out("bad_arguments", f"[{number}] is a text box; use type_text to type into it.", target)
        if target.form is None:
            return out("bad_arguments", f"[{number}] is not in a form, so there is nothing to submit.", target)
        return self._submit(target, approved, out)
    # [/excerpt: browser_act]

    def _submit(self, target: Element, approved: bool, out) -> dict:
        form = self.page.forms[target.form]
        key = (form.method, form.action)
        if key not in FORMS:
            return out("refused", f"The form goes to {form.method.upper()} {form.action}, which the shop does not have.", target)
        values = dict(form.hidden)
        values.update({e.name: e.value for e in self.page.elements if e.kind == "textbox" and e.form == target.form and e.name})
        if key == NEEDS_APPROVAL and not approved:
            return out("needs_approval", "“Confirm order” places an order. The host does not let the agent do that by itself: "
                                         "the run waits for a person to approve or reject it.", target)
        state = self.state
        if key == ("get", "/search"):
            query = values.get("q", "")[:MAX_TEXT]
            state["searches"].append(query)
            self._open("/search?" + urlencode({"q": query}))
            return out("ran", f"Searched for “{query}”.", target)
        if key == ("post", "/basket/add"):
            product, quantity = values.get("product"), values.get("quantity", "").strip()
            if product not in PRODUCTS:
                return out("tool_error", "The shop does not sell that product.", target)
            if not quantity.isdigit() or not 1 <= int(quantity) <= MAX_QUANTITY:
                return out("tool_error", f"The shop refused the form: Quantity must be a whole number from 1 to {MAX_QUANTITY}.", target)
            state["basket"][product] = min(MAX_QUANTITY, state["basket"].get(product, 0) + int(quantity))
            self._open("/basket")
            return out("ran", f"Added {quantity} × {PRODUCTS[product][0]} to the basket.", target)
        if key == ("post", "/basket/remove"):
            product = values.get("product")
            if product not in state["basket"]:
                return out("tool_error", "That product is not in the basket.", target)
            del state["basket"][product]
            self._open("/basket")
            return out("ran", f"Removed {PRODUCTS[product][0]} from the basket.", target)
        if key == ("post", "/checkout"):
            name = " ".join(values.get("name", "").split())
            if not name or len(name) > MAX_TEXT:
                return out("tool_error", "The shop refused the form: a name for delivery is needed.", target)
            state["name"] = name
            self._open("/confirm")
            return out("ran", f"Saved the delivery name “{name}”.", target)
        # The approved order.
        if not state["basket"] or not state["name"]:
            return out("tool_error", "There is nothing to confirm.", target)
        number = len(state["orders"]) + 1
        state["orders"].append({"number": number, "items": dict(state["basket"]), "name": state["name"],
                                "total_pence": basket_total(state["basket"])})
        state["basket"] = {}
        self._open("/order-placed")
        return out("ran", f"Placed order number {number}.", target)

    def snapshot(self) -> dict:
        """The shop's state and where the browser is, for the record and to carry on after an approval."""
        return {"state": json.loads(json.dumps(self.state)), "address": self.page.address, "history": list(self.history)}
