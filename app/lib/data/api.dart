import 'dart:convert';

import 'package:http/http.dart' as http;
import 'package:shared_preferences/shared_preferences.dart';

/// RE:PLAY accounts live in the same Supabase project the website uses, so a
/// login created on the web works here without a second account.
class ReplayApi {
  ReplayApi({http.Client? client}) : _client = client ?? http.Client();

  static const String base = 'https://aeionnfxlppyalbcfbtz.supabase.co';
  static const String anonKey =
      'eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImFlaW9ubmZ4bHBweWFsYmNmYnR6Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3OTgxMjQwNDMsImV4cCI6MjExMzcwMDA0M30.aadLo9NzbFE7_CQ4maFZlZ-5zGSwKvaGIQuaIWt_gOU';

  static const String _refreshKey = 'replay.refresh_token';

  final http.Client _client;

  Map<String, String> get _headers => {
        'apikey': anonKey,
        'Content-Type': 'application/json',
      };

  Future<Session> signIn(String email, String password) async {
    final response = await _client.post(
      Uri.parse('$base/auth/v1/token?grant_type=password'),
      headers: _headers,
      body: jsonEncode({'email': email.trim(), 'password': password}),
    );
    if (response.statusCode != 200) {
      throw AuthException(_readError(response));
    }
    final data = jsonDecode(response.body) as Map<String, dynamic>;
    final session = await _sessionFrom(data);
    await _remember(data['refresh_token'] as String?);
    return session;
  }

  /// Returns the saved session, or null when there is nothing to restore.
  Future<Session?> restore() async {
    final prefs = await SharedPreferences.getInstance();
    final token = prefs.getString(_refreshKey);
    if (token == null || token.isEmpty) return null;
    try {
      final response = await _client.post(
        Uri.parse('$base/auth/v1/token?grant_type=refresh_token'),
        headers: _headers,
        body: jsonEncode({'refresh_token': token}),
      );
      if (response.statusCode != 200) {
        await _forget();
        return null;
      }
      final data = jsonDecode(response.body) as Map<String, dynamic>;
      final session = await _sessionFrom(data);
      await _remember(data['refresh_token'] as String?);
      return session;
    } catch (_) {
      return null;
    }
  }

  Future<void> signOut(Session session) async {
    try {
      await _client.post(
        Uri.parse('$base/auth/v1/logout'),
        headers: {..._headers, 'Authorization': 'Bearer ${session.accessToken}'},
      );
    } catch (_) {
      // A failed sign-out still clears this device.
    }
    await _forget();
  }

  Future<void> requestPasswordReset(String email) async {
    final response = await _client.post(
      Uri.parse('$base/auth/v1/recover'),
      headers: _headers,
      body: jsonEncode({'email': email.trim()}),
    );
    if (response.statusCode >= 300) {
      throw AuthException(_readError(response));
    }
  }

  Future<void> changePassword(Session session, String password) async {
    final response = await _client.put(
      Uri.parse('$base/auth/v1/user'),
      headers: {..._headers, 'Authorization': 'Bearer ${session.accessToken}'},
      body: jsonEncode({'password': password}),
    );
    if (response.statusCode >= 300) {
      throw AuthException(_readError(response));
    }
  }

  Future<Session> _sessionFrom(Map<String, dynamic> data) async {
    final token = data['access_token'] as String;
    final user = data['user'] as Map<String, dynamic>;
    final id = user['id'] as String;
    final rows = await _select(token, 'profiles', 'select=*&id=eq.$id');
    if (rows.isEmpty) {
      throw const AuthException(
        'This login has no RE:PLAY profile yet. Ask the admin to approve the account.',
      );
    }
    final profile = Profile.fromRow(rows.first);
    if (profile.status.isNotEmpty && profile.status != 'approved') {
      throw AuthException(
        profile.status == 'pending'
            ? 'This account is still waiting for admin approval.'
            : 'This account is marked ${profile.status}. Ask the RE:PLAY admin for access.',
      );
    }
    Club? club;
    if (profile.clubId != null && profile.clubId!.isNotEmpty) {
      final clubRows = await _select(token, 'clubs', 'select=*&id=eq.${profile.clubId}');
      if (clubRows.isNotEmpty) club = Club.fromRow(clubRows.first);
    }
    return Session(
      accessToken: token,
      refreshToken: data['refresh_token'] as String?,
      profile: profile,
      club: club,
    );
  }

  Future<List<Map<String, dynamic>>> _select(String token, String table, String query) async {
    final response = await _client.get(
      Uri.parse('$base/rest/v1/$table?$query'),
      headers: {
        'apikey': anonKey,
        'Authorization': 'Bearer $token',
        'Accept': 'application/json',
      },
    );
    if (response.statusCode >= 300) {
      throw AuthException(_readError(response));
    }
    final body = jsonDecode(response.body);
    if (body is! List) return const [];
    return body.cast<Map<String, dynamic>>();
  }

  String _readError(http.Response response) {
    try {
      final body = jsonDecode(response.body);
      if (body is Map) {
        final raw = (body['error_description'] ??
            body['msg'] ??
            body['message'] ??
            body['error'] ??
            '') as String;
        final lower = raw.toLowerCase();
        if (lower.contains('invalid login credentials')) {
          return 'Wrong email or password.';
        }
        if (lower.contains('email not confirmed')) {
          return 'This email is not confirmed yet.';
        }
        if (raw.isNotEmpty) return raw;
      }
    } catch (_) {
      // fall through to the generic message
    }
    return 'Could not reach RE:PLAY (error ${response.statusCode}). Try again.';
  }

  Future<void> _remember(String? refreshToken) async {
    if (refreshToken == null) return;
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString(_refreshKey, refreshToken);
  }

  Future<void> _forget() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.remove(_refreshKey);
  }
}

class AuthException implements Exception {
  const AuthException(this.message);
  final String message;
  @override
  String toString() => message;
}

class Profile {
  const Profile({
    required this.id,
    required this.email,
    required this.name,
    required this.role,
    required this.status,
    required this.language,
    this.clubId,
  });

  factory Profile.fromRow(Map<String, dynamic> row) => Profile(
        id: (row['id'] ?? '') as String,
        email: (row['email'] ?? '') as String,
        name: ((row['full_name'] ?? row['email'] ?? '') as String).trim(),
        role: (row['role'] ?? 'club') as String,
        status: (row['status'] ?? '') as String,
        language: (row['language'] ?? 'en') as String,
        clubId: row['club_id'] as String?,
      );

  final String id;
  final String email;
  final String name;
  final String role;
  final String status;
  final String language;
  final String? clubId;

  String get initials {
    final parts = name.split(RegExp(r'\s+')).where((p) => p.isNotEmpty).toList();
    if (parts.isEmpty) return 'RP';
    if (parts.length == 1) {
      final one = parts.first;
      return one.substring(0, one.length >= 2 ? 2 : 1).toUpperCase();
    }
    return (parts.first[0] + parts.last[0]).toUpperCase();
  }
}

class Club {
  const Club({
    required this.id,
    required this.name,
    required this.nameAr,
    required this.crest,
    required this.primary,
    required this.accent,
    required this.hasMatchData,
  });

  factory Club.fromRow(Map<String, dynamic> row) => Club(
        id: (row['id'] ?? '') as String,
        name: (row['name'] ?? '') as String,
        nameAr: (row['name_ar'] ?? '') as String,
        crest: (row['crest'] ?? '') as String,
        primary: (row['color_primary'] ?? '') as String,
        accent: (row['color_accent'] ?? '') as String,
        hasMatchData: (row['has_match_data'] ?? true) == true,
      );

  final String id;
  final String name;
  final String nameAr;
  final String crest;
  final String primary;
  final String accent;
  final bool hasMatchData;
}

class Session {
  const Session({
    required this.accessToken,
    required this.refreshToken,
    required this.profile,
    this.club,
  });

  final String accessToken;
  final String? refreshToken;
  final Profile profile;
  final Club? club;
}
