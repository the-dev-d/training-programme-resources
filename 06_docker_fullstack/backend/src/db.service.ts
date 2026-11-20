import { Injectable, Logger, OnModuleDestroy, OnModuleInit } from '@nestjs/common';
import { Pool } from 'pg';

@Injectable()
export class DbService implements OnModuleInit, OnModuleDestroy {
  private readonly logger = new Logger('Database');
  // "db" in DATABASE_URL is the compose service name → Docker DNS
  private readonly pool = new Pool({ connectionString: process.env.DATABASE_URL });

  async onModuleInit() {
    await this.pool.query('SELECT 1');
    this.logger.log('connected to postgres');
  }

  onModuleDestroy() {
    return this.pool.end();
  }

  query(sql: string, params: unknown[] = []) {
    return this.pool.query(sql, params);
  }
}
