import { Controller, Get, Logger } from '@nestjs/common';
import { hostname } from 'node:os';
import { QUOTES } from './quotes';

@Controller()
export class QuotesController {
  private readonly logger = new Logger('Quotes');

  @Get('quote')
  random() {
    const quote = QUOTES[Math.floor(Math.random() * QUOTES.length)];
    this.logger.log(`served "${quote.text.slice(0, 40)}…"`);
    // servedBy = container hostname → shows load balancing when scaled
    return { ...quote, servedBy: hostname() };
  }

  @Get('health')
  health() {
    return { status: 'ok' };
  }
}
