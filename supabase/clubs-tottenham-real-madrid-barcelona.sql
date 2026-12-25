-- three more demo clubs, same pattern as El Zohour: the club row carries the
-- identity and colours, the account's profile row points at the club.
-- Accounts: tottenham@club.com, realmadrid@club.com, barcelona@club.com (demo password).
-- Club names stay short on purpose: the hero prints the Latin name and the Arabic
-- calligraphic mark side by side, and a long name collides with the mark.

-- three more demo clubs: identity row, account, approved profile
-- same pattern as El Zohour: club row carries the colours, the profile carries the club

insert into public.clubs
  (name, name_ar, slug, crest, color_primary, color_primary_dark,
   color_accent, color_accent_dark, color_support, color_support_dark)
select 'Tottenham', 'توتنهام', 'tottenham', 'TH',
       '#132257', '#7A8AC0', '#4C5B8C', '#AAB4D8', '#8C8F96', '#C3C6CC'
where not exists (select 1 from public.clubs where slug = 'tottenham');

insert into public.clubs
  (name, name_ar, slug, crest, color_primary, color_primary_dark,
   color_accent, color_accent_dark, color_support, color_support_dark)
select 'Real Madrid', 'ريال مدريد', 'real-madrid', 'RM',
       '#A8874C', '#D8B96A', '#1F3A6E', '#7C9BD0', '#9AA3B2', '#C9CFD9'
where not exists (select 1 from public.clubs where slug = 'real-madrid');

insert into public.clubs
  (name, name_ar, slug, crest, color_primary, color_primary_dark,
   color_accent, color_accent_dark, color_support, color_support_dark)
select 'Barcelona', 'برشلونة', 'barcelona', 'BAR',
       '#A50044', '#E2456F', '#004D98', '#6E9BD8', '#EDBB00', '#F3D46A'
where not exists (select 1 from public.clubs where slug = 'barcelona');

-- accounts
insert into auth.users
  (instance_id, id, aud, role, email, encrypted_password, email_confirmed_at,
   raw_app_meta_data, raw_user_meta_data, created_at, updated_at,
   confirmation_token, recovery_token, email_change_token_new, email_change)
select '00000000-0000-0000-0000-000000000000', gen_random_uuid(),
       'authenticated', 'authenticated', v.email,
       crypt('replay123', gen_salt('bf')), now(),
       '{"provider":"email","providers":["email"]}'::jsonb, '{}'::jsonb,
       now(), now(), '', '', '', ''
from (values ('tottenham@club.com'),
             ('realmadrid@club.com'),
             ('barcelona@club.com')) as v(email)
where not exists (select 1 from auth.users u where u.email = v.email);

insert into auth.identities
  (id, provider_id, user_id, identity_data, provider, last_sign_in_at, created_at, updated_at)
select gen_random_uuid(), u.id::text, u.id,
       jsonb_build_object('sub', u.id::text, 'email', u.email),
       'email', now(), now(), now()
from auth.users u
where u.email in ('tottenham@club.com','realmadrid@club.com','barcelona@club.com')
  and not exists (select 1 from auth.identities i where i.user_id = u.id);

-- approved club profiles, each bound to its club row
insert into public.profiles (id, email, full_name, role, status, club_id)
select u.id, u.email, c.name, 'club', 'approved', c.id
from auth.users u
join (values ('tottenham@club.com','tottenham'),
             ('realmadrid@club.com','real-madrid'),
             ('barcelona@club.com','barcelona')) as m(email, slug) on m.email = u.email
join public.clubs c on c.slug = m.slug
on conflict (id) do update set
  role = 'club', status = 'approved', club_id = excluded.club_id;

select c.slug, c.name, c.name_ar, c.crest, c.color_primary, c.color_accent
from public.clubs c order by c.slug;
select p.email, p.role, p.status, c.slug
from public.profiles p left join public.clubs c on c.id = p.club_id
order by p.email;
