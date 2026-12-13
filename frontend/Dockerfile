# syntax=docker/dockerfile:1
FROM node:24.12.0-alpine@sha256:c921b97d4b74f51744057454b306b418cf693865e73b8100559189605f6955b8 AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html tsconfig.json vite.config.ts playwright.config.ts playwright.live.config.ts ./
COPY src ./src
COPY tests ./tests
COPY e2e ./e2e
RUN npm run build

FROM nginx:1.30.8-alpine-slim@sha256:e9eaa7298465eab06d618c51556fdcf3fb5061f9ff40bd28ee898fbd7ee7f900
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf.template /etc/nginx/legal-gyaan.conf.template
COPY --chmod=755 docker/40-render-nginx.sh /docker-entrypoint.d/40-render-nginx.sh
EXPOSE 80
