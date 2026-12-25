-- club identity + colour set live on the club row, not in the code
alter table public.clubs
  add column if not exists slug text,
  add column if not exists crest text,
  add column if not exists color_primary text,
  add column if not exists color_primary_dark text,
  add column if not exists color_accent text,
  add column if not exists color_accent_dark text,
  add column if not exists color_support text,
  add column if not exists color_support_dark text;

update public.clubs set
  name = 'Al Ahly SC',
  name_ar = 'الأهلي',
  slug = 'al-ahly',
  crest = 'AS',
  color_primary = '#B0152B',
  color_primary_dark = '#E2455A',
  color_accent = '#B4861F',
  color_accent_dark = '#D8A94A',
  color_support = '#1D6A48',
  color_support_dark = '#4FA47A'
where name in ('Al Ahly SC', 'Al Ahly') or name_ar = 'الأهلي';

insert into public.clubs
  (name, name_ar, slug, crest, color_primary, color_primary_dark,
   color_accent, color_accent_dark, color_support, color_support_dark)
select 'El Zohour SC', 'الزهور', 'el-zohour', 'ZS',
       '#14524A', '#4FA88F', '#B07A24', '#DDB86A', '#3E5A6E', '#8FA9BE'
where not exists (select 1 from public.clubs where slug = 'el-zohour');

-- second club account, so the theme switch can be proven from two logins
insert into auth.users
  (instance_id, id, aud, role, email, encrypted_password, email_confirmed_at,
   raw_app_meta_data, raw_user_meta_data, created_at, updated_at,
   confirmation_token, recovery_token, email_change_token_new, email_change)
select '00000000-0000-0000-0000-000000000000', gen_random_uuid(),
       'authenticated', 'authenticated', 'club2@nilefc.com',
       crypt('replay123', gen_salt('bf')), now(),
       '{"provider":"email","providers":["email"]}'::jsonb, '{}'::jsonb,
       now(), now(), '', '', '', ''
where not exists (select 1 from auth.users where email = 'club2@nilefc.com');

insert into auth.identities
  (id, provider_id, user_id, identity_data, provider, last_sign_in_at, created_at, updated_at)
select gen_random_uuid(), u.id::text, u.id,
       jsonb_build_object('sub', u.id::text, 'email', u.email),
       'email', now(), now(), now()
from auth.users u
where u.email = 'club2@nilefc.com'
  and not exists (select 1 from auth.identities i where i.user_id = u.id);

insert into public.profiles (id, email, full_name, role, status, club_id)
select u.id, u.email, 'Youssef Kamal', 'club', 'approved',
       (select id from public.clubs where slug = 'el-zohour')
from auth.users u
where u.email = 'club2@nilefc.com'
on conflict (id) do update set
  role = 'club', status = 'approved',
  club_id = (select id from public.clubs where slug = 'el-zohour');

select name, name_ar, slug, crest, color_primary, color_accent, color_support from public.clubs order by name;
select p.email, p.role, p.status, c.name as club from public.profiles p left join public.clubs c on c.id = p.club_id order by p.email;
