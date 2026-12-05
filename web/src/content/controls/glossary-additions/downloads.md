### Concurrent downloads (downloads at once, max-concurrent-downloads)

The most downloads a program transfers at the same time; the rest wait in a queue.
The download program aria2 calls this `--max-concurrent-downloads` ("Set the maximum
number of parallel downloads for every queue item", default 5). The lab's setting is
Downloads at once, from 1 to 8, default 2. Source: the aria2c manual
(https://aria2.github.io/manual/en/html/aria2c.html); the lab's side is
`server/modellab/downloads/service.py`.
