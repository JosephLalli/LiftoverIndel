# First release and Bioconda submission

1. After the CLI changes land, tag the approved release commit. The draft
   recipe assumes `v0.1.0` and the Python package version `0.1.0`. Update
   both together if the release version changes.
2. Download the tagged source archive linked in the recipe. Compute its
   SHA-256 and replace `RELEASE_TARBALL_SHA256` in `meta.yaml`.
3. Copy `recipes/liftoverindel` into a checkout of
   [bioconda-recipes](https://github.com/bioconda/bioconda-recipes). Follow the
   [Bioconda contribution workflow](https://bioconda.github.io/contributor/workflow.html)
   for lint, build, and test before opening the submission PR.
4. After Bioconda publishes the package, check the published package in a
   fresh environment and add its installation command to the project README.
