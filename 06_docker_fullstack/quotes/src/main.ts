import 'reflect-metadata';
import { Logger } from '@nestjs/common';
import { NestFactory } from '@nestjs/core';
import { hostname } from 'node:os';
import { AppModule } from './app.module';

async function bootstrap() {
  const app = await NestFactory.create(AppModule);
  app.enableShutdownHooks(); // graceful stop on `docker stop` (SIGTERM)
  const port = Number(process.env.PORT ?? 5000);
  await app.listen(port, '0.0.0.0');
  Logger.log(`quotes service on :${port} (container ${hostname()})`, 'Bootstrap');
}
bootstrap();
