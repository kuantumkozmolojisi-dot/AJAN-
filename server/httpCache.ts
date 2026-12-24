import { createHash } from 'node:crypto';
import type { Request, Response } from 'express';

interface CachedSnapshot { body:string; etag:string; expiresAt:number; cacheControl:string; }
const snapshots = new Map<string,CachedSnapshot>();
const MAX_SNAPSHOT_ENTRIES=24;
const MAX_CACHEABLE_BYTES=512*1024;

export function createSnapshotEtag(body:string):string {
  return `"${createHash('sha256').update(body).digest('base64url')}"`;
}
export function requestMatchesEtag(header:string|undefined,etag:string):boolean {
  if(!header)return false;
  const canonical=(value:string)=>{
    const trimmed=value.trim();
    return trimmed.startsWith('W/') ? trimmed.slice(2) : trimmed;
  };
  return header.split(',').some((candidate)=>{
    const value=candidate.trim();
    return value==='*'||canonical(value)===canonical(etag);
  });
}

/** Bounded LRU snapshot cache. Matching ETags return 304 with no JSON body. */
export function sendCachedJson<T>(req:Request,res:Response,key:string,ttlMs:number,load:()=>T):void {
  const now=Date.now();
  let entry=snapshots.get(key);
  if(!entry||entry.expiresAt<=now){
    const body=JSON.stringify(load());
    const etag=createSnapshotEtag(body);
    const maxAge=Math.max(0,Math.floor(ttlMs/1000));
    entry={body,etag,expiresAt:now+Math.max(1,ttlMs),cacheControl:`public, max-age=${maxAge}, stale-while-revalidate=${maxAge*4}`};
    snapshots.delete(key);
    if(Buffer.byteLength(body,'utf8')<=MAX_CACHEABLE_BYTES){
      if(snapshots.size>=MAX_SNAPSHOT_ENTRIES){
        const oldest=snapshots.keys().next().value;
        if(oldest!==undefined)snapshots.delete(oldest);
      }
      snapshots.set(key,entry);
    }
  }else{
    snapshots.delete(key);
    snapshots.set(key,entry);
  }
  res.setHeader('Cache-Control',entry.cacheControl);
  res.setHeader('ETag',entry.etag);
  res.setHeader('Vary','Accept-Encoding');
  res.setHeader('X-Content-Type-Options','nosniff');
  if(requestMatchesEtag(req.headers['if-none-match'],entry.etag)){res.status(304).end();return;}
  res.status(200);
  res.setHeader('Content-Type','application/json; charset=utf-8');
  res.send(entry.body);
}
