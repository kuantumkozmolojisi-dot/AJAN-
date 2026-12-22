/**
 * Basit Kayma Pencereli İstek Sınırlayıcı (Rate Limiter)
 *
 * Bellek içinde IP başına istek sayısını sınırlar; kullanıcı kodu
 * veya hassas veri kesinlikle loglanmaz.
 */

interface Bucket {
  timestamps: number[];
}

export class SlidingWindowRateLimiter {
  private buckets = new Map<string, Bucket>();
  private readonly maxRequests: number;
  private readonly windowMs: number;

  constructor(maxRequests: number, windowMs: number) {
    this.maxRequests = maxRequests;
    this.windowMs = windowMs;
  }

  check(key: string): { allowed: boolean; retryAfterSec: number; remaining: number } {
    const now = Date.now();
    const cutoff = now - this.windowMs;
    const bucket = this.buckets.get(key) ?? { timestamps: [] };
    bucket.timestamps = bucket.timestamps.filter((t) => t > cutoff);

    if (bucket.timestamps.length >= this.maxRequests) {
      const oldest = bucket.timestamps[0] ?? now;
      const retryAfterSec = Math.max(1, Math.ceil((oldest + this.windowMs - now) / 1000));
      this.buckets.set(key, bucket);
      return { allowed: false, retryAfterSec, remaining: 0 };
    }

    bucket.timestamps.push(now);
    this.buckets.set(key, bucket);

    // Eski boş kayıtları periyodik temizle (bellek büyümesini önler)
    if (this.buckets.size > 2000) {
      for (const [k, v] of this.buckets.entries()) {
        const filtered = v.timestamps.filter((t) => t > cutoff);
        if (filtered.length === 0) this.buckets.delete(k);
        else v.timestamps = filtered;
      }
    }

    return {
      allowed: true,
      retryAfterSec: 0,
      remaining: Math.max(0, this.maxRequests - bucket.timestamps.length),
    };
  }
}
