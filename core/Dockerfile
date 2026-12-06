# syntax=docker/dockerfile:1.7
FROM golang:1.27-alpine3.24 AS build
WORKDIR /src
COPY go.mod ./
RUN --mount=type=secret,id=build_ca,required=false \
    if [ -f /run/secrets/build_ca ]; then cat /run/secrets/build_ca >> /etc/ssl/certs/ca-certificates.crt; fi
COPY main.go ./
RUN CGO_ENABLED=0 go build -trimpath -ldflags='-s -w' -o /server .

FROM alpine:3.25
COPY --from=build /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=build /server /server
USER 10001:10001
EXPOSE 8080
CMD ["/server"]
