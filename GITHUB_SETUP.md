# Push this project to GitHub

The local repository already exists with a meaningful commit history. The
GitHub username in the report is `GiorgosChar01`.

## Option A — create the repository in the browser (recommended)

1. Open https://github.com/new.
2. Repository name: `mast6100-telco-churn`.
3. Visibility: **Public** (the marker must be able to access it).
4. Do **not** tick “Add a README”, “Add .gitignore” or “Choose a license” —
   the local repository already has these.
5. Click **Create repository**.
6. In PowerShell, from the project folder:

```powershell
cd C:\Users\gchar\OneDrive\project01\mast6100_churn_project
git remote add origin https://github.com/GiorgosChar01/mast6100-telco-churn.git
git push -u origin main
```

If `origin` already exists, use:

```powershell
git remote set-url origin https://github.com/GiorgosChar01/mast6100-telco-churn.git
git push -u origin main
```

7. Open the repository in a browser and confirm that the commits and files are
   visible. Copy the URL into the report if your username differs.

## Option B — GitHub CLI

Install the GitHub CLI and authenticate once:

```powershell
winget install --id GitHub.cli
gh auth login
```

Choose **GitHub.com**, **HTTPS**, and authenticate in the browser. Then, from
the project folder:

```powershell
cd C:\Users\gchar\OneDrive\project01\mast6100_churn_project
gh repo create mast6100-telco-churn --public --source=. --remote=origin --push
```

If you want me to run the creation/push command, authenticate `gh` on your
machine and tell me when it is done. Do **not** send your GitHub password or a
personal access token in chat.

## After pushing

- Check that the repository is public and that the report's GitHub URL matches
  the repository URL.
- The Moodle upload is still the formal submission: upload the report PDF, the
  slides PDF, and the code ZIP separately.
- The GitHub link supplements the Moodle upload; it does not replace it.
