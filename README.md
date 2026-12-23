# MyPocketAI

An adaptive, privacy-first AI assistant that organises phone galleries using natural-language prompts.

## Status
Organises photos and videos with local AI: recognises what's shown (CLIP),
hears what's said in videos (Whisper), searches by meaning, and learns from
corrections. Comes with a password-protected web page.

## Getting started
```
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m mypocketai.web set-password   # once: choose the web page password
python -m mypocketai.web      # open the gallery in your browser
python -m mypocketai          # text-only app (describe and classify)
python -m pytest              # run the tests
python -m ruff check mypocketai tests   # check the code for mistakes and leftovers
python -m mypocketai.compare  # keyword vs AI classifier
```

## Privacy
All processing happens on this computer. The AI model is downloaded once and
then runs offline. User corrections are saved in `data/`, which Git ignores.

## Remote access (opening the page from another network)

This lets you open MyPocketAI in a browser on your phone or another device,
from any Wi-Fi or mobile data, with nothing installed on that device. It uses
**Cloudflare Tunnel**, which gives your computer a temporary public `https://`
address that forwards to the page running on your computer.

### Before you start
- **Personal computers only.** Never do this on a work or school computer:
  opening a path from the internet into an employer's computer and network
  usually breaks IT policy, and they may be able to see your photos anyway.
- **Set a password first** (`python -m mypocketai.web set-password`). With a
  public address, the password is the only thing between your photos and
  anyone who finds the link. Use at least 10 characters; a short phrase like
  `purple tiger eats noodles` works well.
- **Your computer is the server.** It must be switched on, awake, and running
  MyPocketAI whenever you want to open the page.

### Steps
1. Install Cloudflare's tunnel program, `cloudflared` (one time):
   ```
   winget install --id Cloudflare.cloudflared
   ```
   Close and reopen the terminal afterwards so Windows finds it.
2. In one terminal, start MyPocketAI as usual:
   ```
   python -m mypocketai.web
   ```
3. In a **second** terminal, start the tunnel:
   ```
   cloudflared tunnel --url http://127.0.0.1:5000
   ```
   After a few seconds it prints an address like
   `https://some-random-words.trycloudflare.com`.
4. Open that address in your phone's browser and log in with your password.
5. When you're done, press **Ctrl + C** in **both** terminals. The address
   stops working straight away.

### Good to know
- **The address changes every time** you start the tunnel, and it is only
  as secret as you keep it. Don't post it anywhere.
- **Only run the tunnel while you're using it.** When it's closed, nothing
  can reach your computer.
- **The connection is encrypted** (`https://`) between your phone and
  Cloudflare, and between Cloudflare and your computer. Cloudflare passes
  the traffic along; your photos and the AI stay on your computer.
- **Lockouts affect you too.** After 5 wrong passwords, logins pause for
  5 minutes for everyone, including you. If you're locked out unexpectedly,
  someone may be guessing: close the tunnel and set a new password.
- **If you think the password leaked**, run
  `python -m mypocketai.web set-password` again. Every logged-in device is
  logged out.
- `trycloudflare.com` addresses are meant for personal and testing use and
  can occasionally be slow or unavailable. A permanent address of your own
  needs a free Cloudflare account and a domain name: see Cloudflare's
  "Cloudflare Tunnel" documentation.

## Project layout
- `mypocketai/`: application code (the Python package)
- `tests/`: automated tests
