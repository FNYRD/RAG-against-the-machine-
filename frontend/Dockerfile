FROM node:26-alpine AS build

WORKDIR /app

COPY package.json package-lock.json ./

RUN npm ci

COPY . .

RUN npm run build

FROM nginx:1.31.11-alpine-slim

COPY --from=build /app/dist /usr/share/nginx/html