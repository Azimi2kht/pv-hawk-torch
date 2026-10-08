# Publishing this fork as pv-hawk-torch

The upstream Git history and MIT attribution are retained. `upstream` points to LukasBommes/PV-Hawk; configure your own GitHub repository as `origin` before publishing.

1. Review the migration diff and `MIGRATION.md`, then commit it.
2. Create an empty GitHub repository named `pv-hawk-torch` in your account.
3. Add its URL with `git remote add origin <your-repository-url>`.
4. Push your reviewed commit with `git push -u origin HEAD:main`.

The checkpoints are larger than ordinary GitHub Git file limits. They are ignored and must not be force-added. Users can run the built-in downloader, or you can attach converted `.pth` files and their conversion manifests to a GitHub release.

For a container release, build `docker build --target full -t <your-registry>/pv-hawk-torch:<version> .`, test it, and then push that tag under your own account. No image/repository has been published automatically. The optional documentation workflow uploads an artifact and does not deploy to the upstream project's Pages site.
