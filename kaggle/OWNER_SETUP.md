# Kaggle setup: your part (about 10 minutes)

Kaggle is a free Google website that lends you a real graphics card (GPU) for
about 30 hours a week. Atlas's big experiments need one; your laptop doesn't have one.

**Only you do these steps.** Claude never creates accounts, never types your
password, and never looks at your secret key file. Cost: $0, no card needed.

## A. Make the account
1. Open **https://www.kaggle.com** in your normal browser.
2. Click **Register** (top right).
3. Choose **Register with Google** (easiest) or **Register with your email**.
4. Pick a username, accept Kaggle's terms if you are happy with them, and finish.
   If you used email, open the confirmation email and click the link.

## B. Verify your phone (needed for the GPU and internet in notebooks)
5. Click your **round profile picture** (top right) → **Settings**.
6. Find **Phone verification** → **Not verified** → click it.
7. Enter your phone number, then type the code Kaggle texts you.
   It should now say **Verified**. (Without this, Kaggle won't give a GPU or
   let a notebook download the Qwen models.)

## C. Make your key file (`kaggle.json`)
8. Still on **Settings**, scroll down to the **API** section.
9. Click **Create New Token**.
   - If you see two sections, use the one called **Legacy API Credentials** →
     **Create New Token**. That is the one that downloads a file.
10. Your browser downloads a small file named **`kaggle.json`** (usually into
    your **Downloads** folder). **Do not open it, paste it, or send it to anyone,
    including Claude.** It works like a password for your Kaggle account.

## D. Put the key file where the Kaggle tool looks
11. Press **Windows key + R**, type `%USERPROFILE%` and press **Enter**.
    A folder opens (it is `C:\Users\<your name>`).
12. In that folder, check for a folder named **`.kaggle`** (with the dot).
    If it isn't there: right-click an empty spot → **New** → **Folder** → name it
    **`.kaggle`** (dot included) → Enter.
    (If Windows refuses the name, type `.kaggle.` with a dot at the end too;
    Windows then removes the last dot for you.)
13. Move **`kaggle.json`** from **Downloads** into that **`.kaggle`** folder.
    The final place is: `C:\Users\<your name>\.kaggle\kaggle.json`

## E. Tell Claude it's done
14. Come back to this chat and type: **"Kaggle token is in place."**
    Claude will then run one harmless check (`kaggle kernels list --mine`,
    which only lists your own notebooks; a new account has none) and tell
    you what it sees. Nothing runs on the GPU until you say OK.

## Good to know
- Everything Claude sends to Kaggle is **private** (only you can see it).
- Free limit: about 30 GPU-hours per week; each run stops by itself after 12 hours.
  Our plan uses about 11 hours in total (at most 13.5) (see `PLAN.md`).
- To cancel any time: on kaggle.com → **Code** → **Your Work**, open a running
  notebook and click **Stop session**. To revoke the key: Settings → API →
  **Expire Token**.
