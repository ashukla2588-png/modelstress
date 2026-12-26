# ModelStress V1.0 hosting guide

The static portfolio lives in `docs/`. The interactive dashboard uses a single Docker web service. Publishing either requires a separate manual action. The CI workflow builds and tests locally on its runner.

## Verify the release candidate

Use a clean checkout of the reviewed release. The container build uses the checked-in experiment CSVs, so review them against the screenshots and findings before publishing. The portfolio shows a frozen research snapshot from [commit 5b6b447](https://github.com/ashukla2588-png/modelstress/blob/5b6b4474551194266c815cc6c51a01e00ccc11ca/data/evaluation/blur-phase6-results.csv). 100 planned evaluations, 52 completed, 45 correct responses and 86.5% observed accuracy. The snapshot records 0 API errors, 1 rate-limited evaluation and 47 pending evaluations. Accuracy uses completed responses only. The expanded study remains interim. The site and dashboard do not poll a live experiment. Keep private files, keys, local checkpoints and research-test images outside the build context.

1. Check the [Actions workflow](../.github/workflows/ci.yml). Require the new Render job to pass the production package audits, image scan, health checks, memory-limited smoke test and graceful stop. Review the full Python and frontend audits separately.
2. The [Pillow advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-rr9w-vmjp-9cg9) remains open in the research environment. The build uses the pinned renderer for trusted synthetic PNGs. The public image excludes Pillow and the research packages. Resolve the full audit before treating the release as fully verified.
3. Run the following from the repository root on a Docker host. Use an unused port and a fresh container name. The test matches the free service's CPU and memory ceilings.

```sh
docker build --pull -f deploy/render.Dockerfile -t modelstress-render:local .
docker run -d --name modelstress-preview --read-only --tmpfs /tmp:size=32m,mode=1777 \
  --cap-drop ALL --security-opt no-new-privileges --cpus 0.1 --memory 512000000 \
  --memory-swap 512000000 -e PORT=18082 -p 127.0.0.1:18082:18082 modelstress-render:local
docker inspect --format '{{.State.Health.Status}}' modelstress-preview
```

Once healthy, open http://127.0.0.1:18082 and run these checks.

```sh
python3 deploy/smoke.py --url http://127.0.0.1:18082 --load-seconds 12
docker stats --no-stream modelstress-preview
docker exec modelstress-preview cat /sys/fs/cgroup/memory.peak
docker stop --time 30 modelstress-preview
docker inspect --format '{{.State.ExitCode}}' modelstress-preview
docker rm modelstress-preview
```

Check for an exit code of zero and ample memory headroom. The image has only the API, Nginx, static assets, development image files, immutable SQLite and precomputed statistics. To refresh the snapshot, rebuild from reviewed CSVs and update the portfolio figures and screenshots together. All five screenshots are stored in `docs/images/` and linked directly from the landing page.

## Render web service

The free plan suits a portfolio demonstration. The [compute plan](https://render.com/docs/compute-plans) provides 0.1 CPU and 512 MB RAM. [Free services](https://render.com/docs/free) spin down after 15 minutes idle, take about a minute to wake and share 750 monthly instance hours per workspace. Hobby workspaces include [5 GB monthly outbound bandwidth](https://render.com/docs/outbound-bandwidth) and [500 build minutes](https://render.com/docs/build-pipeline). Check available allowances and billing settings before creating the service. Set a zero spend limit where offered and stop if a paid option is required. The application needs no disk, database service or model credentials.

1. In Render, select **New → Web Service** and connect the reviewed GitHub repository. Choose the approved branch and a unique service name. Select **Docker**, the **Free** instance, and a supported region. Set automatic deployment to **Off**.
2. Leave the root directory blank. Set **Dockerfile Path** to `./deploy/render.Dockerfile` and the build context to `.`. Leave Docker Command empty. Set **Health Check Path** to `/api/healthz`. Leave `PORT` to Render. Nginx listens on that port and proxies to one loopback Uvicorn worker. The supervisor drains requests on SIGTERM within Render's [30-second default](https://render.com/docs/deploys).
3. Confirm the price and allowances before selecting **Create Web Service**. Check build logs, health, memory and CPU after startup. The image runs as UID 10001 and uses read-only database access. Render manages its own ephemeral filesystem. Docker's local read-only root flag is specific to the local and CI runs.
4. Check the assigned HTTPS URL and run `python3 deploy/smoke.py --url https://YOUR-SERVICE.onrender.com` with the actual address. Verify all five views and inspect the first request after idle time. Use the standard smoke test without a load test on the hosted service.
5. Once the address is verified, replace the `demo.html` link in `docs/index.html` with the exact HTTPS URL. Until then the link opens an explanatory page with local setup and screenshots.

[Docker settings](https://render.com/docs/docker) · [Service ports](https://render.com/docs/web-services) · [Health checks](https://render.com/docs/health-checks)

## GitHub Pages

1. Preview with `python3 -m http.server 8090 --bind 127.0.0.1 --directory docs` and open http://127.0.0.1:8090. Confirm the findings, five screenshot links, repository links and demo destination.
2. After approval, publish the reviewed files on the chosen branch. In GitHub open **Settings → Pages → Build and deployment**. Choose **Deploy from a branch**, select **main** and **/docs**, then save. The directory includes `.nojekyll` and uses relative asset URLs for project-site hosting.
3. Check the Pages build and the URL shown in Settings. The expected project URL is `https://ashukla2588-png.github.io/modelstress/`. Verify navigation, mobile layout and screenshots there. The portfolio can be published with the demo status page while the interactive service is pending.

[GitHub Pages publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
