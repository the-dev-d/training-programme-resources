import {
  BadRequestException, Body, ConflictException, Controller, HttpCode, Logger, Post, UnauthorizedException,
} from '@nestjs/common';
import { JwtService } from '@nestjs/jwt';
import { DbService } from './db.service';
import { hashPassword, verifyPassword } from './password';

type Credentials = { username?: string; password?: string };

function validate(body: Credentials) {
  const username = (body.username ?? '').trim();
  const password = body.password ?? '';
  if (!/^[a-zA-Z0-9_.-]{3,32}$/.test(username))
    throw new BadRequestException('Username must be 3–32 chars: letters, numbers, _ . -');
  if (password.length < 6) throw new BadRequestException('Password must be at least 6 characters');
  return { username, password };
}

@Controller('auth')
export class AuthController {
  private readonly logger = new Logger('Auth');

  constructor(private readonly db: DbService, private readonly jwt: JwtService) {}

  @Post('register')
  async register(@Body() body: Credentials) {
    const { username, password } = validate(body);
    try {
      await this.db.query('INSERT INTO users (username, password_hash) VALUES ($1, $2)', [
        username,
        await hashPassword(password),
      ]);
    } catch (e: any) {
      if (e.code === '23505') throw new ConflictException('Username already taken');
      throw e;
    }
    this.logger.log(`registered ${username}`);
    return this.issue(username);
  }

  @Post('login')
  @HttpCode(200)
  async login(@Body() body: Credentials) {
    const { username, password } = validate(body);
    const { rows } = await this.db.query('SELECT password_hash FROM users WHERE username = $1', [username]);
    if (!rows[0] || !(await verifyPassword(password, rows[0].password_hash)))
      throw new UnauthorizedException('Invalid username or password');
    await this.db.query(
      'UPDATE users SET login_count = login_count + 1, last_login = now() WHERE username = $1',
      [username],
    );
    this.logger.log(`login ${username}`);
    return this.issue(username);
  }

  private async issue(username: string) {
    return { token: await this.jwt.signAsync({ sub: username }) };
  }
}
