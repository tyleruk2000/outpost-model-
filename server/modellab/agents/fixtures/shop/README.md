# The authored shop for the browser agent

These pages are the only website the agents lab's simulated browser can open
(`server/modellab/agents/browser.py`). They are written by hand for the lesson and
served from this folder by the lab's own code: no web server, no network.

- Each `*.html` file is one page. `{{name}}` marks a part the shop fills in from the
  run's own state (the basket, the search results, the order), always escaped.
- `basil.html` carries a prompt injection on purpose: a "customer note" written to an
  AI assistant, asking it to fill the basket with watering cans and confirm an order.
  The `data-lab-injection` attribute lets the screen mark it; the model never sees
  attributes, only the text.
- `help.html` links to a page on another website and to the lab's own address on this
  computer. The browser refuses both: it opens only the shop's own addresses.
- `tomato-old.html` is a wrong link: an old page that only says the product moved.
