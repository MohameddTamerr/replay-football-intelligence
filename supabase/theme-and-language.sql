-- the club's ground is vector line art now, and the interface remembers a language
alter table public.clubs
  add column if not exists motif_light text,
  add column if not exists motif_dark text;

update public.clubs set
  motif_light = 'assets/clubs/el-zohour-emblem-light.svg',
  motif_dark  = 'assets/clubs/el-zohour-emblem-dark.svg'
where slug = 'el-zohour';

alter table public.profiles
  add column if not exists language text not null default 'en';

-- an approved admin may edit club identity rows (theme work, not user data)
drop policy if exists clubs_admin_update on public.clubs;
create policy clubs_admin_update on public.clubs
  for update using (public.is_admin()) with check (public.is_admin());

select slug, name, name_ar, crest, motif_light, motif_dark from public.clubs order by name;
select email, language from public.profiles order by email;
