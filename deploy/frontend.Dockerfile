FROM node:24-alpine AS build
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN --network=none npm run build

FROM nginx:1.30-alpine AS runtime
RUN apk upgrade --no-cache && apk add --no-cache 'busybox>=1.37.0-r32'
COPY deploy/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /app/frontend/dist /usr/share/nginx/html
USER 101:101
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=4s --start-period=5s --retries=3 \
  CMD ["wget", "-q", "-T", "3", "-O", "/dev/null", "http://127.0.0.1:8080/api/healthz"]
ENTRYPOINT ["nginx", "-g", "daemon off;"]
