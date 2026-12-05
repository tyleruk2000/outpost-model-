# Run the lab on another computer

The computer that starts Model lab keeps the datasets, trains the model and saves the checkpoints. You can use a browser on a second computer to control it. The machine name in the header tells you where the work happens. A file you **upload** comes from your browser's computer. A **shared folder** is on the computer running the lab.

## Use an SSH tunnel

If you can already sign in to the other computer using SSH, keep the lab's normal local settings.

1. On the computer with the lab installed, open a terminal in the repository and run `scripts/start.sh`. Leave it running.
2. On your own computer, open a terminal. Replace `name@lab-machine` with your login and the address you use for SSH. Run the following command and leave it running.

   ```sh
   ssh -N -L 127.0.0.1:8322:127.0.0.1:8321 name@lab-machine
   ```

3. Open `http://127.0.0.1:8322` in your own browser. SSH encrypts the connection and delivers it on the lab machine's local address. Your SSH login controls access.
4. Press Ctrl-C in the SSH terminal to close the tunnel. The lab keeps running until you stop it on the other computer.

The first port in the command belongs to your browser's computer. If it is in use, change `8322` in the command and the browser address. If the lab uses a different port, replace `8321` with that port.

## Use network mode on a trusted home network

1. On the lab computer, choose an existing folder containing documents you want to use. The following example creates a folder in your home directory. Put a plain-text or Markdown file in it.

   ```sh
   mkdir -p "$HOME/lab-texts"
   ```

2. Open a terminal in the lab repository on that computer. Start the lab with the folders you want to share.

   ```sh
   MODELLAB_NETWORK=1 MODELLAB_ROOTS="$HOME/lab-texts" scripts/start.sh
   ```

3. The terminal lists addresses. On the second computer, open the address containing the lab machine's network name or home-network IP address. The addresses containing `127.0.0.1`, `localhost` or `[::1]` lead back to the computer running your browser.
4. On the first network-mode start, copy the access token from the lab terminal into **Access token** and choose **Open lab**. The browser returns to the page you opened. Keep the token private. Someone with it can use this lab, including its training, downloads, settings and data reset.
5. Open **Datasets**, choose **New dataset**, name it and choose **Folder**. Select a **Shared folder**, choose a subfolder if needed, then choose **Add source** and **Make dataset**. Open the new dataset from the list. When it says **Ready**, look under **The start of the text** for writing from the folder on the lab computer.
6. Stop the lab with Ctrl-C on the lab computer. To return to local-only use, start it again without the network settings.

The server keeps the token in `access-token` inside its data folder, readable and writable only by the account running it. Later starts print the file's location. Open it locally to copy the token again. The browser keeps a sign-in cookie for its session. **Sign out of this browser** on the Settings page, or clearing the site's cookies, signs that browser out. The cookie holds a code made from the token, so a copy of it keeps working until the token is replaced. Resetting datasets and runs keeps the token. To replace a lost or shared token, stop the server, remove its `access-token` file deliberately and restart in network mode. All browsers must sign in again.

### Choose addresses and folders

- Set `MODELLAB_ROOTS` to full paths. On macOS and Linux, separate multiple paths with a colon. For example, `MODELLAB_ROOTS="$HOME/lab-texts:/Volumes/LabDrive/shared"` allows both folders. A disconnected drive can stay in the list. Reconnect the original drive to use the data on it.
- Folder sources, portable dataset exports saved on the server, archives and registered storage locations must be inside a shared root. Choose the smallest folders you want people with access to use. An archive or registered location must also meet its usual storage checks.
- The lab ordinarily uses its hostname and the addresses of its network interfaces. To choose the names it accepts, set `MODELLAB_HOSTS` to comma-separated names or IP addresses, such as `MODELLAB_HOSTS=lab-machine,192.168.1.20`. Use the actual name or address of your computer, without a port. An accepted name must resolve to an interface where the lab is listening. For example, a bind to a specific home-network IP address only listens on that address.
- Network mode listens on all IPv4 interfaces by default. To listen on just one, add `MODELLAB_BIND=192.168.1.20` with the machine's actual address. `PORT` changes the listening port.
- Programs using the OpenAI-compatible API need that API switched on in **Settings**. Enter a reachable lab address and port, followed by `/v1`, as the program's base URL. With the default access-token protection, only a loopback connection is exempt from the token. Other connections use the token as a Bearer API key, even when the program runs on the lab computer. Browser sign-in only covers the lab's web app. Keep the key out of addresses, source code and shared logs.

### What crosses the network

With a direct `http://` connection, the token, sign-in cookie, prompts, replies and files travel without encryption. Someone able to observe or change that traffic could read it or gain access. Use this mode only on a network you trust. Keep the lab off the public internet and leave router port forwarding disabled. For access away from home, use the SSH tunnel above or an encrypted private network such as Tailscale with access restricted to the people who should use the lab.

The lab accepts a browser request only from a page at the address the request was sent to: the same scheme, name and port. A web page from another program on the lab computer, served on another port, cannot use your sign-in. This works through the SSH tunnel's port and through a Docker port mapping without extra settings. A proxy that receives `https://` and forwards plain `http://` to the lab is refused, because the page and the lab then see different schemes. Over a private network such as Tailscale, open the lab's own address and port.

A local forwarding service can make remote traffic appear to come from the lab computer itself. Keep such a service private and authenticated. The lab uses the address of the actual connection for its local exemption.

## Choose whether this deployment requires an access token

`MODELLAB_REQUIRE_ACCESS_TOKEN` defaults to `1`: network connections need the
access token. Set it to `0` before starting the server to remove that sign-in
requirement. Anyone who can reach this deployment can then use its training,
downloads, settings and data controls. The startup message states which mode
is active. Restart the server when changing this setting.

```sh
MODELLAB_NETWORK=1 MODELLAB_REQUIRE_ACCESS_TOKEN=0 MODELLAB_ROOTS="$HOME/lab-texts" scripts/start.sh
```

Host/origin checks, the selected shared folders, private-data acknowledgements
and reset confirmation still apply. This setting does not expose every folder
on the computer. It also removes the Bearer-token requirement for the optional
OpenAI-compatible API when that API is switched on in Settings.

Set `MODELLAB_REQUIRE_ACCESS_TOKEN=1` again, or leave it unset, to restore the
normal requirement. Disabling sign-in leaves any existing token file untouched;
re-enabling reuses it. The server creates no token file while protection is off.
