# Uploading This Repository to GitHub

The GitHub web uploader may fail with:

```text
Yowza, that's a lot of files. Try uploading fewer than 100 at a time.
```

That happens because the included CUBS dataset contains many image and mask files. Use Git from the terminal or GitHub Desktop instead of browser upload.

## Recommended: Terminal Upload

Create an empty GitHub repository in the browser first. Do not add a README/license/gitignore there, because this folder already contains those files.

Then run these commands from this folder:

```bash
cd /Users/nicolai/Documents/Bachelors/github_upload_cubs_lumen_segmentation

git init
git add .
git commit -m "Initial release: CUBS lumen segmentation experiments"

git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
git push -u origin main
```

Replace:

```text
YOUR_USERNAME/YOUR_REPOSITORY_NAME
```

with your actual GitHub repository path.

## Alternative: GitHub Desktop

1. Open GitHub Desktop.
2. Choose **Add Existing Repository**.
3. Select:

```text
/Users/nicolai/Documents/Bachelors/github_upload_cubs_lumen_segmentation
```

4. Commit all files.
5. Publish repository.

## Notes

- No file in this folder should exceed GitHub's 100 MB file limit.
- The folder is large because it includes the CUBS dataset.
- SAM2 checkpoints and trained model checkpoints are intentionally excluded.
- Clinical data are intentionally excluded.

