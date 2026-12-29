// Yükleme yanıtındaki durumun arayüze doğru taşınması (Y-34).
import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:local_deep_research_interface/services/api_services.dart';

Future<Map<String, dynamic>> yukle(Object? govde, {int kod = 200}) {
  final sahteSunucu = MockClient((_) async {
    return http.Response.bytes(
      utf8.encode(jsonEncode(govde)),
      kod,
      headers: {'content-type': 'application/json'},
    );
  });
  return http.runWithClient(
    () => ApiService.uploadPdfBase64(Uint8List.fromList([1]), 'x.pdf'),
    () => sahteSunucu,
  );
}

void main() {
  test('sunucu hata bildirirse başarılı görünmez', () async {
    const mesaj = 'x.pdf indekslenemedi (0/3 vektör indeks güncellendi)';
    final sonuc = await yukle({'status': 'error', 'message': mesaj});

    expect(sonuc['status'], 'error');
    expect(sonuc['message'], mesaj);
  });

  test('durum alanı yoksa başarı sayılmaz', () async {
    final sonuc = await yukle({'chunks_added': 3});

    expect(sonuc['status'], 'error');
    expect(sonuc['message'], isNotEmpty);
  });

  test('yanıt beklenen biçimde değilse hata döner', () async {
    expect((await yukle(['beklenmeyen']))['status'], 'error');
    expect((await yukle({}, kod: 500))['status'], 'error');
  });

  test('başarılı yüklemede alanlar korunur', () async {
    final sonuc = await yukle({
      'status': 'success',
      'message': 'x.pdf başarıyla işlendi (1/3 vektör indeks güncellendi)',
      'chunks_added': 8,
      'pages_processed': 2,
    });

    expect(sonuc['status'], 'success');
    expect(sonuc['message'], contains('başarıyla işlendi (1/3'));
    expect(sonuc['chunks_added'], 8);
    expect(sonuc['pages'], 2);
  });
}
