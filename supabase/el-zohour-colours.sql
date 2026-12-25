alter table public.clubs
  add column if not exists motif_light text,
  add column if not exists motif_dark text;

update public.clubs set
  color_primary      = '#951A1D',
  color_primary_dark = '#C4484A',
  color_accent       = '#1B3687',
  color_accent_dark  = '#7C9BD8',
  color_support      = '#8A8D96',
  color_support_dark = '#C6C6CC',
  motif_light        = 'assets/clubs/el-zohour-motif-light.png',
  motif_dark         = 'assets/clubs/el-zohour-motif-dark.png'
where slug = 'el-zohour';

select name, name_ar, crest, color_primary, color_primary_dark, color_accent, color_accent_dark, color_support, color_support_dark, motif_light, motif_dark
from public.clubs order by name;
