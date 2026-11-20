import { Controller, Get, Logger, Req, UnauthorizedException, UseGuards } from '@nestjs/common';
import { hostname } from 'node:os';
import { AuthGuard } from './auth.guard';
import { DbService } from './db.service';

// "quotes" is the compose service name → Docker DNS (round-robins across replicas)
const QUOTES_URL = process.env.QUOTES_URL ?? 'http://localhost:5000';

@Controller('quote')
@UseGuards(AuthGuard)
export class QuoteController {
  private readonly logger = new Logger('Quote');

  constructor(private readonly db: DbService) {}

  @Get()
  async get(@Req() req: any) {
    const { rows } = await this.db.query(
      'SELECT username, login_count, created_at FROM users WHERE username = $1',
      [req.username],
    );
    // Token valid but user gone → e.g. the volume was wiped
    if (!rows[0]) throw new UnauthorizedException('User no longer exists');

    let quote = null;
    let quoteError = null;
    try {
      const res = await fetch(`${QUOTES_URL}/quote`, { signal: AbortSignal.timeout(2000) });
      if (!res.ok) throw new Error(`status ${res.status}`);
      quote = await res.json();
    } catch (e: any) {
      this.logger.warn(`quotes service unreachable: ${e.message}`);
      quoteError = 'Quote service is unreachable';
    }

    return {
      user: { username: rows[0].username, logins: rows[0].login_count, since: rows[0].created_at },
      quote,
      quoteError,
      backend: hostname(),
    };
  }
}
